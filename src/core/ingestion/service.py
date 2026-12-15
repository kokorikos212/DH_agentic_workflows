"""Ingestion pipeline services shared by the REST routers and the terminal.

Multimodal harvest (yt-dlp AudioDownloader), Whisper ASR, document OCR,
sandbox file listing, the full single-video stream pipeline, and whole-
channel registration/processing — all wrapping the two vendored engines under
``engines/``. Long pipelines accept an optional ``job`` (JobState) and
broadcast deterministic progress into it.
"""

import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import pandas as pd

from ..discourse_graph import build_discourse_graph, ttl_to_graph_json
from .jobs import JOB_MANAGER, JobState
from .persistence import register_yt_download

logger = logging.getLogger("talos.core.ingestion.service")


def _persist_ingest(event: str, data: Dict[str, Any], *,
                    level: str = "info") -> None:
    """Write one ingestion row without ever failing the pipeline."""
    try:
        from ..telemetry import log_rag_nlp

        log_rag_nlp(event, data, level=level)
    except Exception:  # noqa: BLE001 — telemetry must not break ingestion
        logger.debug("could not persist ingestion telemetry", exc_info=True)

LANG_MAP = {"Greek": "el", "English": "en", "Czech": "cs", "Auto-Detect": None}
_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

# ── Whisper ASR model selection ─────────────────────────────────────────────
#: The ingestion entry point transcribes audio documents with Whisper Large
#: V3 by default — the most accurate openai-whisper checkpoint.
DEFAULT_WHISPER_MODEL = "large-v3"

#: Models an HTTP caller may request.  This is deliberately an allowlist:
#: openai-whisper treats any unknown name as a *filesystem path* and loads it
#: with ``torch.load`` (which executes pickled code), so a request must never
#: be able to name its own checkpoint file.  Operators can still point the
#: environment variable at a custom local checkpoint.
WHISPER_MODEL_CHOICES = (
    "large-v3",
    "large-v3-turbo",
    "medium",
    "small",
    "base",
    "tiny",
)

#: Operator lever, exported from the project .env by app.py.  Accepts an
#: openai-whisper size (``large-v3``), an ``openai/whisper-*`` Hub id, or a
#: local checkpoint path.
WHISPER_MODEL_ENV = "TALOS_WHISPER_MODEL"


def normalize_whisper_model(name: str) -> str:
    """Turn an ``openai/whisper-large-v3`` Hub id into ``large-v3``.

    ``openai-whisper`` names its checkpoints by size (the checkpoint file is
    ``<size>.pt``), so the Hub-style id the engine config uses would otherwise
    be treated as a path and fail.  Anything else is returned unchanged.
    """
    name = (name or "").strip()
    prefix = "openai/whisper-"
    if name.lower().startswith(prefix):
        return name[len(prefix):]
    return name


def resolve_whisper_model(requested: Optional[str] = None) -> str:
    """Resolve the Whisper checkpoint used by the ingestion entry point.

    Precedence: an explicit request (allowlisted), then
    ``TALOS_WHISPER_MODEL`` from the environment/.env, then the platform
    default (``large-v3``).  Raises :class:`ValueError` for an unsupported
    request so the endpoint can answer with a readable error instead of
    letting ``torch.load`` touch an attacker-supplied path.
    """
    candidate = (requested or "").strip()
    if candidate:
        name = normalize_whisper_model(candidate)
        if name not in WHISPER_MODEL_CHOICES:
            raise ValueError(
                f"Unsupported Whisper model {candidate!r}. Choose one of: "
                + ", ".join(WHISPER_MODEL_CHOICES))
        return name

    configured = (os.environ.get(WHISPER_MODEL_ENV) or "").strip()
    if configured:
        return normalize_whisper_model(configured)
    return DEFAULT_WHISPER_MODEL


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


def _project_rel_path(path: str, project_dir: Path) -> Optional[str]:
    """Project-relative form of a harvested file, or None when it is outside.

    The browser addresses sandbox files by relative path (``/api/files/
    download``); the absolute server path a downloader returns means nothing
    to a remote client.
    """
    try:
        return str(Path(path).resolve().relative_to(project_dir.resolve()))
    except (OSError, ValueError):
        return None


_PLAYLIST_TOTAL_RE = re.compile(r"^Playlist '.*?':\s*(\d+)\s+entries$")
_PLAYLIST_ENTRY_RE = re.compile(r"^\[(\d+)/(\d+)\]\s+(.+)$")
_MEDIA_SAVED_RE = re.compile(r"^✅ Media saved to (.+)$")
_SINGLE_PROGRESS_RE = re.compile(r"^⬇ Progress: (\d+)%$")


class _DownloadTelemetry:
    """Translate yt-dlp downloader events into counted job telemetry.

    The engine speaks in raw lines (``Playlist 'X': 40 entries``,
    ``[7/40] Title``, ``✅ Media saved to …``). A job's log wants the story:
    how much of the queue exists, which track is downloading now, and how many
    are done — plus progress that tracks the queue rather than the wall clock.
    Unknown lines (warnings, the final summary) pass through untouched, and
    extractor URLs are dropped because the title already arrived.
    """

    def __init__(self, job: JobState) -> None:
        self.job = job
        self.total: Optional[int] = None
        self.done = 0
        self.title: Optional[str] = None

    def _progress(self) -> float:
        if not self.total:
            return 5.0
        # The download owns most of the bar; the pipeline's own ticks handle
        # the stages after it.
        return round(5.0 + 90.0 * self.done / self.total, 1)

    def __call__(self, msg: str) -> None:
        logger.info("[yt] %s", msg)

        m = _PLAYLIST_TOTAL_RE.match(msg)
        if m:
            self.total = int(m.group(1))
            self.done = 0
            self.job.update(stage="downloading", progress=5.0,
                            detail=f"0/{self.total} completed")
            self.job.log(f"Playlist: {self.total} video(s) to download")
            return

        m = _PLAYLIST_ENTRY_RE.match(msg)
        if m:
            idx, total, title = int(m.group(1)), int(m.group(2)), m.group(3)
            self.total = total
            self.job.update(stage="downloading", progress=self._progress(),
                            detail=f"{self.done}/{total} completed — "
                                   f"downloading {title}")
            self.job.log(f"[{idx}/{total}] Downloading: {title}")
            return

        m = _MEDIA_SAVED_RE.match(msg)
        if m:
            name = Path(m.group(1)).name
            if self.total:
                self.done += 1
                self.job.update(stage="downloading", progress=self._progress(),
                                detail=f"{self.done}/{self.total} completed")
                self.job.log(f"✅ Completed ({self.done}/{self.total}): {name}")
            else:
                self.job.update(stage="downloading", detail=f"Saved {name}")
                self.job.log(f"✅ Saved: {name}")
            return

        if msg.startswith("⬇ Downloading:"):
            # "<url> (fmt=…)" is extractor noise; the title line (and, in a
            # playlist, the [i/N] line) already says what is downloading.
            if "(fmt=" in msg:
                return
            if self.total is None:
                self.title = msg.split(": ", 1)[-1].strip()
                self.job.update(stage="downloading",
                                detail=f"Downloading {self.title}")
                self.job.log(msg)
            return

        m = _SINGLE_PROGRESS_RE.match(msg)
        if m:
            pct = int(m.group(1))
            # A playlist's bar follows the completed-track count, not the
            # percentage of whichever entry is downloading now.
            if self.total is None:
                detail = f"Downloading {self.title}" if self.title else "Downloading"
                self.job.update(stage="downloading",
                                progress=round(5.0 + 0.9 * pct, 1),
                                detail=f"{detail} — {pct}%")
            return

        if msg.startswith("▶ Playlist:"):
            return  # the "N entries" line right after it is the useful one

        self.job.log(msg)


def ingest_stream(url: str, fmt: str, user_id: str, project_id: str,
                  on_event: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Harvest a video/audio stream via yt-media-pipeline AudioDownloader.

    A playlist initiator is routed to ``download_playlist``, which saves every
    entry under a folder named after the playlist and returns one path per
    file; a video (or an initiator that could not be classified) goes through
    ``download_video`` as before. The result carries ``kind: "playlist"`` with
    ``files``/``directory``/``playlist_title`` for the former.

    ``on_event`` receives every downloader status line; by default they go to
    the server log. The background job passes a :class:`_DownloadTelemetry`
    that also turns them into counted progress.
    """
    from core.audio import AudioDownloader  # yt-media-pipeline
    from src.config import resolve_project_dir  # Digital_Humanities

    if not url.strip():
        return {"ok": False, "error": "Empty stream URL."}
    project_dir = resolve_project_dir(user_id, project_id)
    _persist_ingest("stream_harvest_start", {
        "url": url[:300],
        "format": fmt,
        "user_id": user_id,
        "project_id": project_id,
    })
    out_dir = project_dir / "input" / "audio"
    logger.info("[ingest:stream] downloading '%s' as %s → %s (user=%s, project=%s)",
                url, fmt, out_dir, user_id, project_id)
    try:
        # on_event forwards every downloader status line to the server log
        # ("⬇ Downloading: <title>", "✅ Media saved to …") for live debugging.
        dl = AudioDownloader(
            output_directory=str(out_dir),
            on_event=on_event or (lambda msg: logger.info("[yt] %s", msg)))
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
                _persist_ingest("stream_harvest_failed", {
                    "url": url[:300], "kind": "playlist",
                    "error": "playlist produced no files",
                }, level="warn")
                return {"ok": False,
                        "error": "Playlist download produced no files "
                                 "(unavailable, private or empty?)."}
            _persist_ingest("stream_harvest_complete", {
                "url": url[:300], "kind": "playlist",
                "files": len(files), "directory": directory,
                "user_id": user_id, "project_id": project_id,
            })
            return {"ok": True, "kind": "playlist", "files": files,
                    "file_path": files[0], "directory": directory,
                    # What the Studio turns into the "download all" archive link.
                    "directory_rel_path": _project_rel_path(directory,
                                                            project_dir),
                    "playlist_title": Path(directory).name,
                    "detail": f"{len(files)} files → {directory}",
                    "message": f"Downloaded playlist '{Path(directory).name}'"}
        path = dl.download_video(url, fmt=fmt)
        logger.info("[ingest:stream] download+conversion finished in %.1fs → %s",
                    time.monotonic() - _t0, path)
        if not path:
            logger.warning("[ingest:stream] downloader returned no path (unavailable/private?)")
            _persist_ingest("stream_harvest_failed", {
                "url": url[:300], "kind": "video",
                "error": "downloader returned no path",
            }, level="warn")
            return {"ok": False, "error": "Downloader returned no path (video unavailable?)."}
        # Reuse the info dict already extracted during the download so the
        # SQL-registration step doesn't hit YouTube a second time.
        _persist_ingest("stream_harvest_complete", {
            "url": url[:300], "kind": "video", "file_path": str(path),
            "user_id": user_id, "project_id": project_id,
        })
        return {"ok": True, "file_path": str(path),
                # What the Studio turns into the "download MP3" link.
                "audio_rel_path": _project_rel_path(str(path), project_dir),
                "info": getattr(dl, "last_info", None) or {},
                "message": f"Harvested {url}"}
    except Exception as exc:
        _persist_ingest("stream_harvest_failed", {
            "url": url[:300], "error": str(exc),
        }, level="error")
        return {"ok": False, "error": f"Stream harvest failed: {exc}"}


def transcribe_local_audio(file_path: str, language: str,
                           model: Optional[str] = None) -> Dict[str, Any]:
    """Transcribe an audio document with Whisper Large V3 (local openai-whisper).

    This is the funnel every ingestion ASR path goes through: uploaded audio,
    harvested stream audio, channel batches and the terminal's ``transcribe``
    command.  ``model`` is an optional per-request override (allowlisted);
    otherwise ``TALOS_WHISPER_MODEL`` selects the checkpoint and the default is
    ``large-v3``.
    """
    from core.audio import transcribe_audio  # yt-media-pipeline

    if not file_path:
        return {"ok": False, "error": "No audio file provided."}
    try:
        model_name = resolve_whisper_model(model)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    # Labels from the UI map to ISO codes; a raw code ("en") passes through,
    # and Auto-Detect becomes None so Whisper detects the language itself.
    lang = LANG_MAP.get(language, language) if language else None
    _persist_ingest("whisper_asr_start", {
        "file": Path(file_path).name, "language": language,
        "model": model_name,
    })
    try:
        logger.info("[ingest:asr] transcribing %s (language=%s → %s, model=%s)",
                    file_path, language, lang, model_name)
        _t0 = time.monotonic()
        text = transcribe_audio(file_path, model_name=model_name, language=lang)
        logger.info("[ingest:asr] finished in %.1fs → %d chars (model=%s)",
                    time.monotonic() - _t0, len(text), model_name)
        _persist_ingest("whisper_asr_complete", {
            "file": Path(file_path).name,
            "language": lang,
            "model": model_name,
            "chars": len(text),
            "elapsed_ms": round((time.monotonic() - _t0) * 1000, 1),
        })
        return {"ok": True, "text": text, "model": model_name,
                "engine": "openai-whisper (yt-media-pipeline/core/audio/transcriber.py)"}
    except ImportError as exc:
        _persist_ingest("whisper_asr_failed", {
            "file": Path(file_path).name, "model": model_name,
            "error": f"Whisper not installed ({exc})",
        }, level="error")
        return {"ok": False, "error": f"Whisper not installed ({exc}). Install openai-whisper to enable ASR."}
    except Exception as exc:
        _persist_ingest("whisper_asr_failed", {
            "file": Path(file_path).name, "model": model_name,
            "error": str(exc),
        }, level="error")
        return {"ok": False, "error": f"ASR failed ({model_name}): {exc}"}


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
        _persist_ingest("vlm_ocr_failed", {
            "file": Path(image_path).name, "mode": ocr_mode,
            "error": str(exc),
        }, level="error")
        return {"ok": False, "error": f"OCR failed: {exc}"}
    except Exception as exc:  # noqa: BLE001 — surfaced as a failed result
        logger.warning("[ingest:ocr] unexpected failure: %s", exc)
        _persist_ingest("vlm_ocr_failed", {
            "file": Path(image_path).name, "mode": ocr_mode,
            "error": str(exc),
        }, level="error")
        return {"ok": False, "error": f"OCR failed: {exc}"}

    # A blank completion is a failure, not an empty transcript: the alternative
    # is staging a document in the sandbox that contains nothing.
    if not text.strip():
        _persist_ingest("vlm_ocr_failed", {
            "file": Path(image_path).name, "mode": ocr_mode,
            "error": "OCR returned no text",
        }, level="warn")
        return {"ok": False, "error": "OCR returned no text for this file."}
    _persist_ingest("vlm_ocr_complete", {
        "file": Path(image_path).name, "mode": ocr_mode,
        "chars": len(text),
    })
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


class SandboxPathError(ValueError):
    """A ``rel_path`` that may not be served from the project sandbox."""


def resolve_sandbox_path(user_id: str, project_id: str,
                         rel_path: str) -> tuple[Path, Path]:
    """Resolve ``rel_path`` inside the caller's project sandbox.

    Returns ``(root, target)``. ``..`` segments, absolute paths and symlinks
    pointing out of the sandbox are all rejected, so a crafted path can never
    reach the host filesystem. Raises :class:`SandboxPathError` otherwise —
    this is the one guard every sandbox-serving endpoint goes through, so a
    download cannot be looser than a read.
    """
    from src.config import resolve_project_dir  # Digital_Humanities
    from ..agent.identity import AgentIdError, validate_user_id

    if not user_id or not project_id:
        raise SandboxPathError("user_id and project_id are required.")
    # Both ids name path segments under data/users; reject separators and
    # traversal before building the sandbox root.
    try:
        user_id = validate_user_id(str(user_id))
        project_id = validate_user_id(str(project_id))
    except AgentIdError as exc:
        raise SandboxPathError(str(exc)) from exc
    rel_path = (rel_path or "").strip()
    if not rel_path:
        raise SandboxPathError("rel_path is required.")

    root = resolve_project_dir(user_id, project_id).resolve()
    # An anchored path would make `root / candidate` discard `root` entirely,
    # so it is refused before anything touches the filesystem.
    candidate = Path(rel_path)
    if candidate.is_absolute():
        raise SandboxPathError(
            "rel_path must be relative to the project sandbox.")
    try:
        # resolve() collapses ".." and symlinks so the containment check below
        # sees the real destination.
        target = (root / candidate).resolve()
    except (OSError, ValueError) as exc:
        # pathlib raises rather than reporting a missing file for an embedded
        # NUL byte or an over-long name; that must not escape as a 500.
        raise SandboxPathError(f"Invalid path ({exc}).") from exc
    if not target.is_relative_to(root):
        logger.warning("[sandbox] rejected out-of-sandbox path: %r (user=%s project=%s)",
                       rel_path, user_id, project_id)
        raise SandboxPathError("Path escapes the project sandbox.")
    return root, target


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
    try:
        root, target = resolve_sandbox_path(user_id, project_id, rel_path)
    except SandboxPathError as exc:
        return {"ok": False, "error": str(exc)}
    # Every filesystem call below can raise rather than merely report absence
    # (over-long names, permission errors), so they share one guard.
    try:
        if target.is_dir():
            return {"ok": False, "error": "rel_path points to a directory, not a file."}
        if not target.is_file():
            return {"ok": False, "error": f"No such file in the sandbox: {rel_path}"}
        size = target.stat().st_size
        if size > _MAX_DOC_BYTES:
            return {"ok": False,
                    "error": f"File too large to serve ({size:,} B)."}
        content = target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {"ok": False, "error": f"Could not read {rel_path}: {exc}"}
    return {"ok": True, "content": content,
            "rel_path": str(target.relative_to(root))}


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
                        download_only: bool = False) -> Dict[str, Any]:
    """Harvest (URL or bare YT ID) → SQL registration → Whisper ASR →
    transcript persisted with provenance → knowledge graph synthesis
    (Invariants I–V).

    With ``download_only`` the run stops after the download and returns the
    audio like the transcription panel's own stage results: harvesting is a
    download, and Whisper is started by the user from that panel, where the
    language and task are chosen.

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
    res = ingest_stream(link, fmt, user_id, project_id,
                        on_event=_DownloadTelemetry(job) if job is not None else None)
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
                "directory_rel_path": res.get("directory_rel_path"),
                "playlist_title": res.get("playlist_title"),
                "message": res.get("message"), "stages": stages}
    if download_only:
        # Stop before SQL registration and ASR. The caller stages the audio
        # for transcription instead, so the user picks the language and task
        # and an ASR failure can no longer abort a download that succeeded.
        _tick(100, "completed", "download complete")
        return {"ok": True, "kind": "audio",
                "file_path": res.get("file_path"),
                "audio_rel_path": res.get("audio_rel_path"),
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
    return {"ok": True, "file_path": file_path,
            "audio_rel_path": res.get("audio_rel_path"), "text": transcript,
            "transcript": transcript, "ttl": ttl,
            "nodes": graph_json["nodes"], "edges": graph_json["edges"],
            "note": note, "db_registered": db_ok,
            "video_id": info.get("id"), "engine": asr.get("engine"),
            "rel_path": doc_rel_path, "stages": stages}


def submit_stream_job(url: str, fmt: str, language: str, user_id: str,
                      project_id: str,
                      download_only: bool = True) -> Dict[str, Any]:
    """Run a stream/playlist harvest as a managed job; return its id at once.

    The worker feeds the job from the downloader's own events — playlist
    size, the current track, each completed file — so the Studio can poll
    ``GET /api/jobs/{id}`` and follow the queue live instead of waiting on
    one opaque request. The job's ``result`` is the pipeline's return value.
    """
    def _runner(job: JobState) -> None:
        res = run_stream_pipeline(url, fmt, language, user_id, project_id,
                                  job=job, download_only=download_only)
        job.result = res
        if not res.get("ok"):
            job.error = res.get("error") or "stream download failed"
            job.log(f"ERROR: {job.error}")
            job.update(status="failed", stage="failed", detail=job.error)
            return
        job.update(status="completed", stage="completed",
                   detail="download complete")

    job_id = JOB_MANAGER.submit("stream_download", user_id, project_id, _runner)
    return {"ok": True, "job_id": job_id}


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
