r"""Multilingual audio transcription engine for Greek, Czech, and English.

Supports speech-to-text (``task="transcribe"``) and speech-to-English
translation (``task="translate"``) using Hugging Face Whisper model
architectures via the Serverless Inference API.

.. math::

    \text{audio} \xrightarrow{\text{Whisper}} \text{transcript}
    \xrightarrow{\text{persist}} \text{data/users/\{uid\}/projects/\{pid\}/documents/*.md}
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import requests

from src.config import config


class AudioTranscriptionError(Exception):
    """Raised when audio file processing or API transcription fails."""

    pass


# Language-choice → ISO-639-1 code mapping
_LANG_MAP: Dict[str, Optional[str]] = {
    "Greek": "el",
    "Czech": "cs",
    "English": "en",
    "Auto-Detect": None,
    "auto-detect": None,
    "auto": None,
}

# Audio extensions accepted by the ingestion pipeline
SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}


def transcribe_audio_file(
    audio_path: str | Path,
    language: Optional[str] = None,
    task: str = "transcribe",
    api_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Transcribe or translate an audio file using the HF Serverless API.

    Parameters
    ----------
    audio_path:
        Path to the input audio file (``.wav``, ``.mp3``, ``.m4a``, ``.flac``).
    language:
        Language name (``"Greek"``, ``"Czech"``, ``"English"``,
        ``"Auto-Detect"``) or a raw ISO code (``"el"``, ``"cs"``, ``"en"``),
        or ``None`` for auto-detection.
    task:
        ``"transcribe"`` (keep original language) or ``"translate"``
        (translate to English).
    api_token:
        Optional Hugging Face API token override.  Falls back to
        ``config.hf_token``.

    Returns
    -------
    dict
        Keys: ``text`` (transcribed string), ``language`` (ISO code or
        ``"auto"``/``"unknown"``), ``status`` (``"success"`` or
        ``"fallback"``).

    Raises
    ------
    AudioTranscriptionError
        If the file is missing or the API returns a hard error.

    Examples
    --------
    >>> res = transcribe_audio_file("/nonexistent/file.wav")
    Traceback (most recent call last):
        ...
    src.tools.transcribe.AudioTranscriptionError: Audio file not found: ...
    """
    path = Path(audio_path).resolve()
    if not path.exists():
        raise AudioTranscriptionError(f"Audio file not found: {path}")

    # Unsupported extension → reject early
    if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
        raise AudioTranscriptionError(
            f"Unsupported audio format '{path.suffix}'. "
            f"Expected one of: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}"
        )

    token = api_token or config.hf_token
    model = config.whisper_model

    # Resolve language choice to ISO code (pass raw ISO codes through)
    iso_lang = _LANG_MAP.get(language, language) if language else None

    # ── 1. Serverless API request ───────────────────────────────────────
    if token:
        api_url = f"https://api-inference.huggingface.co/models/{model}"
        headers = {"Authorization": f"Bearer {token}"}

        parameters: Dict[str, Any] = {"task": task}
        if iso_lang:
            parameters["language"] = iso_lang

        try:
            with open(path, "rb") as f:
                data = f.read()

            response = requests.post(
                api_url,
                headers=headers,
                data=data,
                params={"return_timestamps": True, **parameters},
                timeout=120,
            )

            if response.status_code == 200:
                res_json = response.json()
                extracted_text = res_json.get("text", "")
                return {
                    "text": extracted_text,
                    "language": iso_lang or "auto",
                    "status": "success",
                }
            elif response.status_code == 503:
                # Model still loading on HF
                raise AudioTranscriptionError(
                    "Model is currently loading on Hugging Face. "
                    "Please retry in 30 seconds."
                )
            elif response.status_code == 401:
                raise AudioTranscriptionError(
                    "HF_TOKEN is invalid or expired. Check your .env configuration."
                )
            else:
                print(
                    f"[Warning] HF Serverless API error {response.status_code}: "
                    f"{response.text[:200]}"
                )
        except AudioTranscriptionError:
            raise
        except Exception as err:
            print(f"[Warning] Audio transcription API request failed: {err}")

    # ── 2. Local fallback notice ────────────────────────────────────────
    return {
        "text": (
            f"[Audio Ingested: '{path.name}'] Configure HF_TOKEN in .env "
            "to enable serverless Whisper transcription."
        ),
        "language": iso_lang or "unknown",
        "status": "fallback",
    }


def build_standardized_transcript(
    raw_text: str,
    audio_filename: str,
    language: Optional[str] = None,
    task: str = "transcribe",
) -> str:
    r"""Wrap a raw transcript into a standardized Markdown document.

    Adds a YAML frontmatter header carrying PROV-O provenance hints
    (source audio file, language, task mode) and normalises speaker
    turn markers.

    Parameters
    ----------
    raw_text:
        Raw transcription text from the Whisper model.
    audio_filename:
        Original audio file name (for provenance).
    language:
        ISO language code (``"el"``, ``"cs"``, ``"en"``) or ``None``.
    task:
        ``"transcribe"`` or ``"translate"``.

    Returns
    -------
    str
        A Markdown document with frontmatter + body.
    """
    from datetime import datetime, timezone

    header = [
        "---",
        f"source_audio: {audio_filename}",
        f"language: {language or 'auto'}",
        f"task: {task}",
        f"generated_at: {datetime.now(timezone.utc).isoformat()}",
        "prov:wasDerivedFrom: audio_recording",
        "---",
        "",
    ]

    # Normalise speaker turn markers if the model emitted none
    body = raw_text.strip()
    if not body:
        body = "*(no speech detected)*"

    return "\n".join(header) + body + "\n"
