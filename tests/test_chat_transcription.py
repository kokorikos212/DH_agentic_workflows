"""POST /api/discourse/canvas-agent-chat/transcribe — voice dictation.

The chat composer records the microphone in the browser and posts the clip
here; the reply is the text the composer inserts, never a message the agent
receives. These tests pin the HTTP contract: multipart field, size limits and
the mapping from transcription failures to status codes. The one expensive
step — the Hugging Face Whisper model — is replaced in the contract tests and
proven separately by the browser E2E run against the real model, so a mocked
test is never the evidence that dictation works.

The container format is real throughout: the browser records webm/Opus, and
``test_browser_webm_opus_is_normalized_to_wav`` decodes exactly that with the
same ffmpeg call the endpoint uses.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app  # noqa: E402 — binds the engines and loads talos_src

CLIENT = TestClient(app)
URL = "/api/discourse/canvas-agent-chat/transcribe"


def _post(data: bytes, filename: str = "clip.webm",
          content_type: str = "audio/webm"):
    return CLIENT.post(
        URL,
        files={"audio": (filename, data, content_type)},
    )


# ── Request validation ──────────────────────────────────────────────────────

def test_empty_recording_is_rejected():
    res = _post(b"")
    assert res.status_code == 400
    body = res.json()
    assert body["ok"] is False
    assert "empty" in body["error"].lower()


def test_oversized_recording_is_rejected_before_asr(monkeypatch):
    from talos_src.core.agent import transcription

    monkeypatch.setattr(transcription, "MAX_AUDIO_BYTES", 1024)
    called = False

    def must_not_run(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("the ASR model must not see an oversized clip")

    monkeypatch.setattr(transcription, "transcribe_audio_bytes", must_not_run)

    res = _post(b"x" * 2048)
    assert res.status_code == 413
    assert "large" in res.json()["error"].lower()
    assert called is False


# ── HTTP contract of the successful path (ASR replaced) ─────────────────────

def test_transcript_is_returned_for_a_multipart_upload(monkeypatch):
    from talos_src.core.agent import transcription

    seen = {}

    def fake_transcribe(data: bytes, *, language: str | None = None) -> str:
        seen["bytes"] = len(data)
        seen["language"] = language
        return "  The budget should protect housing.  "

    monkeypatch.setattr(transcription, "transcribe_audio_bytes", fake_transcribe)

    res = _post(b"\x1aE\xdf\xa3fake-webm-bytes")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["text"] == "The budget should protect housing."
    assert body["model"] == transcription.model_name()
    assert seen == {"bytes": len(b"\x1aE\xdf\xa3fake-webm-bytes"),
                    "language": None}


def test_language_hint_reaches_the_transcriber(monkeypatch):
    from talos_src.core.agent import transcription

    seen = {}

    def fake_transcribe(data: bytes, *, language: str | None = None) -> str:
        seen["language"] = language
        return "Καλημέρα"

    monkeypatch.setattr(transcription, "transcribe_audio_bytes", fake_transcribe)

    res = CLIENT.post(
        URL,
        files={"audio": ("clip.webm", b"\x1aE\xdf\xa3", "audio/webm")},
        data={"language": "el"},
    )
    assert res.status_code == 200
    assert seen["language"] == "el"


# ── Failure mapping ─────────────────────────────────────────────────────────

def test_missing_hugging_face_stack_reports_503(monkeypatch):
    from talos_src.core.agent import transcription

    def unavailable(data: bytes, *, language: str | None = None) -> str:
        raise transcription.TranscriptionUnavailable(
            "The Hugging Face ASR stack is not installed. "
            "Run: venv/bin/pip install 'transformers>=4.46,<5'"
        )

    monkeypatch.setattr(transcription, "transcribe_audio_bytes", unavailable)

    res = _post(b"\x1aE\xdf\xa3")
    assert res.status_code == 503
    assert "transformers" in res.json()["error"].lower()


def test_silence_is_reported_as_no_speech(monkeypatch):
    from talos_src.core.agent import transcription

    def silent(data: bytes, *, language: str | None = None) -> str:
        raise transcription.NoSpeechDetected(
            "No speech detected — try again closer to the microphone."
        )

    monkeypatch.setattr(transcription, "transcribe_audio_bytes", silent)

    res = _post(b"\x1aE\xdf\xa3")
    assert res.status_code == 400
    assert "speech" in res.json()["error"].lower()


def test_undecodable_audio_is_a_400(monkeypatch):
    from talos_src.core.agent import transcription

    def undecodable(data: bytes, *, language: str | None = None) -> str:
        raise transcription.AudioDecodeError(
            "ffmpeg could not decode this recording."
        )

    monkeypatch.setattr(transcription, "transcribe_audio_bytes", undecodable)

    res = _post(b"not audio at all")
    assert res.status_code == 400
    assert "decode" in res.json()["error"].lower()


def test_model_failure_is_a_500_with_the_reason(monkeypatch):
    from talos_src.core.agent import transcription

    def broken(data: bytes, *, language: str | None = None) -> str:
        raise transcription.TranscriptionFailed("CUDA is not the problem; CPU is")

    monkeypatch.setattr(transcription, "transcribe_audio_bytes", broken)

    res = _post(b"\x1aE\xdf\xa3")
    assert res.status_code == 500
    assert "cpu is" in res.json()["error"].lower()


# ── The real browser container, decoded by the real ffmpeg call ─────────────

@pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg is required for ASR"
)
def test_browser_webm_opus_is_normalized_to_wav(tmp_path):
    from talos_src.core.agent.transcription import normalize_audio

    webm = tmp_path / "recording.webm"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.6",
            "-ar", "16000", "-ac", "1", "-c:a", "libopus",
            str(webm),
        ],
        check=True,
    )
    assert webm.stat().st_size > 0

    wav = tmp_path / "normalized.wav"
    normalize_audio(webm, wav)

    with wave.open(str(wav), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getframerate() == 16000
        assert handle.getnframes() > 0
