"""Whisper ASR subsystem: lazy library loading + cached model weights.

Split out of the monolithic ``core/audio.py``. ``whisper`` is imported
lazily so the rest of the pipeline keeps working without the optional
``openai-whisper`` package installed, and loaded models are cached in this
module so repeated calls (e.g. channel ingestion, which transcribes dozens
of files per run) pay the model-load cost once per process.
"""

from __future__ import annotations

import logging
from pathlib import Path
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

#: Loaded Whisper models kept across transcribe_audio calls, keyed by size.
_WHISPER_MODELS: dict = {}

#: Guards the (rare) concurrent first load of a model. Held only around the
#: cache lookup + load, never around transcription, so simultaneous pipeline
#: executions serialize on the load and then run in parallel.
_WHISPER_MODELS_LOCK = threading.Lock()

#: Default model size — the accuracy/speed knee for CPU inference.
DEFAULT_MODEL = "base"

#: Default ISO language hint ("el" = Greek, the Talos corpus default).
DEFAULT_LANGUAGE = "el"


def _import_whisper():
    """Import whisper, raising a helpful error when it is not installed."""
    try:
        import whisper
    except ImportError as e:
        raise ImportError(
            "openai-whisper is required for transcription. "
            "Install it with: pip install openai-whisper"
        ) from e
    return whisper


def load_model(model_name: str = DEFAULT_MODEL):
    """Return a Whisper model, loading (and caching) it on first use.

    Thread-safe: concurrent callers requesting the same uncached model
    block on the lock and are then served the already-loaded instance.
    """
    whisper = _import_whisper()
    _t0 = time.monotonic()
    with _WHISPER_MODELS_LOCK:
        model = _WHISPER_MODELS.get(model_name)
        cached = model is not None
        if model is None:
            model = whisper.load_model(model_name)
            _WHISPER_MODELS[model_name] = model
    logger.info("ASR: model '%s' ready in %.1fs (cached=%s)",
                model_name, time.monotonic() - _t0, cached)
    return model


def transcribe_audio(audio_path: Path | str, model_name: str = DEFAULT_MODEL,
                     language: Optional[str] = DEFAULT_LANGUAGE,
                     fp16: bool = False) -> str:
    """Transcribe an audio file with OpenAI Whisper.

    Parameters
    ----------
    audio_path : Path or str
        Path to the audio file (mp3/webm/m4a/wav).
    model_name : str, optional
        Whisper model size: tiny, base, small, medium, large (default base).
    language : str, optional
        ISO language code hint (default "el" for Greek).
    fp16 : bool, optional
        Half-precision inference (default False). whisper falls back to
        FP32 on CPU anyway, so passing False explicitly skips the wasted
        conversion attempt and its UserWarning.

    Returns
    -------
    str
        The transcribed text.
    """
    _import_whisper()  # fail fast with the install hint before any I/O

    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    logger.info("Transcribing '%s' with Whisper model '%s'",
                audio_path, model_name)
    model = load_model(model_name)
    _t0 = time.monotonic()
    result = model.transcribe(str(audio_path), language=language, fp16=fp16)
    logger.info("ASR: transcribe finished in %.1fs → %d chars",
                time.monotonic() - _t0, len(result["text"]))
    return str(result["text"])
