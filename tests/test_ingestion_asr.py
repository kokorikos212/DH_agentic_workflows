"""Whisper model wiring at the ingestion entry point.

The platform transcribes audio documents with Whisper Large V3 by default.
These tests pin the model resolution (request → environment → default), the
ISO language mapping, and the model form field on the upload/ingest endpoints.
The checkpoint itself is replaced, so the suite never downloads or loads the
multi-gigabyte weights.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from fastapi.testclient import TestClient  # noqa: E402

from app import app as fastapi_app  # noqa: E402
from talos_src.core.ingestion import service as ingest_service  # noqa: E402

CLIENT = TestClient(fastapi_app)


@pytest.fixture
def asr_calls(monkeypatch):
    """Replace the openai-whisper call and record how it was invoked."""
    calls = {}

    def fake_transcribe(audio_path, model_name=None, language=None, fp16=False):
        calls.update(path=audio_path, model_name=model_name,
                     language=language, fp16=fp16)
        return "Καλημέρα σε όλους."

    import core.audio
    monkeypatch.setattr(core.audio, "transcribe_audio", fake_transcribe)
    return calls


# ── Model resolution ────────────────────────────────────────────────────────

def test_default_model_is_whisper_large_v3(monkeypatch, asr_calls):
    monkeypatch.delenv("TALOS_WHISPER_MODEL", raising=False)

    res = ingest_service.transcribe_local_audio("talk.mp3", "Greek")

    assert res["ok"] is True
    assert res["model"] == "large-v3"
    assert asr_calls == {"path": "talk.mp3", "model_name": "large-v3",
                         "language": "el", "fp16": False}


def test_environment_override_accepts_a_hub_id(monkeypatch, asr_calls):
    monkeypatch.setenv("TALOS_WHISPER_MODEL", "openai/whisper-large-v3-turbo")

    res = ingest_service.transcribe_local_audio("talk.mp3", "English")

    assert res["model"] == "large-v3-turbo"
    assert asr_calls["model_name"] == "large-v3-turbo"


def test_explicit_request_wins_over_environment(monkeypatch, asr_calls):
    monkeypatch.setenv("TALOS_WHISPER_MODEL", "medium")

    res = ingest_service.transcribe_local_audio(
        "talk.mp3", "Greek", model="openai/whisper-large-v3")

    assert res["model"] == "large-v3"
    assert asr_calls["model_name"] == "large-v3"


def test_unknown_requested_model_is_rejected_before_loading(monkeypatch, asr_calls):
    """A request must not name a filesystem path: torch.load executes it."""
    res = ingest_service.transcribe_local_audio(
        "talk.mp3", "Greek", model="/tmp/attacker-checkpoint.pt")

    assert res["ok"] is False
    assert "Unsupported Whisper model" in res["error"]
    assert asr_calls == {}


# ── Language hints ──────────────────────────────────────────────────────────

def test_ui_label_maps_to_iso_code(monkeypatch, asr_calls):
    monkeypatch.delenv("TALOS_WHISPER_MODEL", raising=False)
    ingest_service.transcribe_local_audio("talk.mp3", "English")
    assert asr_calls["language"] == "en"


def test_raw_iso_code_passes_through(monkeypatch, asr_calls):
    monkeypatch.delenv("TALOS_WHISPER_MODEL", raising=False)
    ingest_service.transcribe_local_audio("talk.mp3", "en")
    assert asr_calls["language"] == "en"


def test_auto_detect_passes_none(monkeypatch, asr_calls):
    monkeypatch.delenv("TALOS_WHISPER_MODEL", raising=False)
    ingest_service.transcribe_local_audio("talk.mp3", "Auto-Detect")
    assert asr_calls["language"] is None


# ── HTTP entry points forward the model ─────────────────────────────────────

def test_upload_endpoint_forwards_model(monkeypatch):
    captured = {}

    def fake_transcribe(path, language, model):
        captured.update(path=path, language=language, model=model)
        return {"ok": True, "text": "transcript", "model": model}

    monkeypatch.setattr(
        "talos_src.routers.ingest.transcribe_local_audio", fake_transcribe)
    monkeypatch.setattr(
        "talos_src.routers.ingest.persist_transcript",
        lambda *args, **kwargs: "documents/talk_transcript.md")

    res = CLIENT.post(
        "/api/ingest/upload",
        files={"file": ("talk.mp3", b"\xff\xfb\x90\x00fake", "audio/mpeg")},
        data={"mode": "audio", "language": "English", "model": "large-v3",
              "user_id": "_asr_user", "project_id": "_asr_project"},
    )

    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["model"] == "large-v3"
    assert captured["model"] == "large-v3"
    assert captured["language"] == "English"


def test_ingest_endpoint_forwards_model(monkeypatch):
    captured = {}

    def fake_transcribe(path, language, model):
        captured.update(path=path, language=language, model=model)
        return {"ok": True, "text": "transcript", "model": model}

    monkeypatch.setattr(
        "talos_src.routers.ingest.transcribe_local_audio", fake_transcribe)

    res = CLIENT.post(
        "/api/ingest",
        json={"mode": "audio", "file_path": "talk.mp3", "language": "Greek",
              "model": "large-v3-turbo"},
    )

    assert res.status_code == 200
    assert res.json()["model"] == "large-v3-turbo"
    assert captured["model"] == "large-v3-turbo"
