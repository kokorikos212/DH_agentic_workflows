"""Hugging Face Whisper dictation for the agent chat composer.

The browser records a short clip and posts it to
``/api/discourse/canvas-agent-chat/transcribe``; the bytes arrive here. The
checkpoint is a Hugging Face ASR model (``openai/whisper-base`` by default)
executed locally through ``transformers``, so the audio never leaves the
machine and dictation does not depend on serverless inference credits.

The pipeline is built lazily and cached per process: the first dictation
downloads the weights into the Hugging Face cache, later clips only pay the
CPU inference time. Override the checkpoint with ``TALOS_ASR_MODEL`` (any
Whisper-style model on the Hub). The venv installs the CPU torch wheel, so
inference is deliberately single-threaded through ``_INFERENCE_LOCK`` rather
than leaving several clips to fight over the same cores.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import threading
import warnings
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("talos.asr")

#: Hugging Face checkpoint used when ``TALOS_ASR_MODEL`` is unset. Base is
#: the accuracy/speed knee for CPU; small/medium are better if the machine
#: can afford them.
DEFAULT_MODEL = "openai/whisper-base"

#: Hard upload ceiling. A minute of Opus speech is well under a megabyte;
#: this only stops a runaway client from filling memory or the CPU queue.
MAX_AUDIO_BYTES = 25 * 1024 * 1024

#: Loaded pipelines, keyed by checkpoint, so a second dictation skips the
#: (multi-second) model construction.
_PIPELINES: dict[str, Any] = {}
_PIPELINES_LOCK = threading.Lock()

#: Serializes CPU inference. Whisper already uses many threads internally;
#: overlapping requests only make every reply slower.
_INFERENCE_LOCK = threading.Lock()


class TranscriptionError(RuntimeError):
    """Base class for failures that the endpoint maps to HTTP responses."""


class EmptyAudio(TranscriptionError):
    """The upload contained no bytes."""


class AudioTooLarge(TranscriptionError):
    """The upload exceeded :data:`MAX_AUDIO_BYTES`."""


class AudioDecodeError(TranscriptionError):
    """ffmpeg could not decode the client's recording."""


class NoSpeechDetected(TranscriptionError):
    """The clip decoded, but the model found no words in it."""


class TranscriptionUnavailable(TranscriptionError):
    """The Hugging Face stack (transformers, ffmpeg or the model) is missing."""


class TranscriptionFailed(TranscriptionError):
    """The model ran but could not produce a transcript."""


def model_name() -> str:
    """The Hugging Face checkpoint dictation will use."""
    configured = os.environ.get("TALOS_ASR_MODEL", "").strip()
    return configured or DEFAULT_MODEL


def _load_pipeline() -> Any:
    """Return the cached HF ASR pipeline, building it on first use."""
    name = model_name()
    cached = _PIPELINES.get(name)
    if cached is not None:
        return cached

    try:
        from transformers import pipeline as hf_pipeline
    except ImportError as exc:  # optional dependency, lazily required
        raise TranscriptionUnavailable(
            "Voice dictation needs the Hugging Face transformers package. "
            "Install it with: venv/bin/pip install 'transformers>=4.46,<5'"
        ) from exc

    with _PIPELINES_LOCK:
        cached = _PIPELINES.get(name)
        if cached is None:
            logger.info(
                "ASR: loading Hugging Face model %s "
                "(weights are cached after the first download)", name,
            )
            try:
                # The pipeline prints a deprecation notice about forced
                # decoder ids for Whisper; it is transformer-internal noise,
                # not an instruction to the operator.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cached = hf_pipeline(
                        "automatic-speech-recognition", model=name,
                    )
            except Exception as exc:  # noqa: BLE001 — download/load failures
                raise TranscriptionUnavailable(
                    f"Could not load the Hugging Face ASR model {name}: {exc}"
                ) from exc
            _PIPELINES[name] = cached
            logger.info("ASR: model %s ready", name)
    return cached


def normalize_audio(source: Path | str, target: Path | str) -> None:
    """Decode any browser container into 16 kHz mono PCM WAV.

    MediaRecorder writes webm/Opus (Chromium) or mp4/AAC (Safari); Whisper's
    feature extractor wants a sampled waveform. One ffmpeg pass makes both
    containers identical and keeps the model call free of format branches.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise TranscriptionUnavailable(
            "ffmpeg is required to decode microphone recordings. "
            "Install it with: sudo apt install ffmpeg"
        )

    source = Path(source)
    target = Path(target)
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source),
        "-ar", "16000", "-ac", "1", "-f", "wav",
        str(target),
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError(
            "This recording took too long to decode. Try a shorter clip."
        ) from exc
    except OSError as exc:
        raise TranscriptionUnavailable(f"ffmpeg could not start: {exc}") from exc

    if result.returncode != 0 or not target.exists():
        detail = " ".join((result.stderr or "").split())[:300]
        raise AudioDecodeError(
            "ffmpeg could not decode this recording"
            + (f": {detail}" if detail else ".")
        )


def transcribe_audio_bytes(
    data: bytes, *, language: Optional[str] = None,
) -> str:
    """Transcribe one recorded clip with the Hugging Face Whisper model.

    ``language`` is an ISO-639-1 hint (``"el"``, ``"en"``); ``None`` lets
    Whisper detect it. Returns stripped transcript text and raises one of the
    :class:`TranscriptionError` subclasses for the endpoint to map onto HTTP.
    """
    if not data:
        raise EmptyAudio("The recording was empty — hold the mic button and speak.")
    if len(data) > MAX_AUDIO_BYTES:
        raise AudioTooLarge(
            f"The recording is too large ({len(data) // (1024 * 1024)} MB); "
            "keep dictation clips under 25 MB."
        )

    pipeline = _load_pipeline()
    generate_kwargs: dict[str, Any] = {"task": "transcribe"}
    hint = (language or "").strip().lower()
    if hint:
        generate_kwargs["language"] = hint

    with tempfile.TemporaryDirectory(prefix="talos-asr-") as directory:
        raw_path = Path(directory) / "recording.bin"
        raw_path.write_bytes(data)
        wav_path = Path(directory) / "recording.wav"
        normalize_audio(raw_path, wav_path)

        try:
            with _INFERENCE_LOCK, warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = pipeline(str(wav_path), generate_kwargs=generate_kwargs)
        except Exception as exc:  # noqa: BLE001 — surfaced as a 500
            raise TranscriptionFailed(
                f"Whisper could not transcribe this recording: {exc}"
            ) from exc

    text = ""
    if isinstance(result, dict):
        text = str(result.get("text", ""))
    elif isinstance(result, str):
        text = result
    text = text.strip()
    if not text:
        raise NoSpeechDetected(
            "No speech detected — try again closer to the microphone."
        )
    return text
