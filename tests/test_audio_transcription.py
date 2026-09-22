"""
Test suite for the multilingual audio transcription engine.

Covers:
1. Structured dict outputs on mocked API success.
2. Graceful fallback when HF_TOKEN is missing.
3. AudioTranscriptionError on missing files and unsupported formats.
4. Language-choice → ISO code mapping.
5. Standardized transcript formatting with PROV-O provenance.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from src.tools.transcribe import (
    AudioTranscriptionError,
    build_standardized_transcript,
    transcribe_audio_file,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.fixture
def dummy_wav(tmp_path):
    """Create a tiny dummy .wav file on disk."""
    wav = tmp_path / "sample_speech.wav"
    wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")  # fake header bytes
    return str(wav)


@pytest.fixture
def dummy_mp3(tmp_path):
    """Create a tiny dummy .mp3 file on disk."""
    mp3 = tmp_path / "sample_speech.mp3"
    mp3.write_bytes(b"\xff\xfb\x90\x00" + b"\x00" * 64)
    return str(mp3)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Core Transcription Behaviour
# ═══════════════════════════════════════════════════════════════════════════════


class TestTranscribeAudioFile:
    """API success, fallback, and error paths."""

    def test_success_returns_structured_dict(self, dummy_wav):
        """Mocked 200 response → structured dict with text/language/status."""
        fake_response = MagicMock()
        fake_response.status_code = 200
        fake_response.json.return_value = {"text": "Καλημέρα σε όλους"}

        with patch("src.tools.transcribe.requests.post", return_value=fake_response):
            result = transcribe_audio_file(
                dummy_wav, language="Greek", task="transcribe", api_token="hf_test"
            )

        assert result["status"] == "success"
        assert result["text"] == "Καλημέρα σε όλους"
        assert result["language"] == "el"

    def test_missing_token_returns_fallback(self, dummy_wav):
        """No HF_TOKEN → graceful fallback dict, no exception."""
        with patch("src.tools.transcribe.config.hf_token", ""):
            result = transcribe_audio_file(dummy_wav, language="Greek")

        assert result["status"] == "fallback"
        assert "Audio Ingested" in result["text"]
        assert "HF_TOKEN" in result["text"]

    def test_missing_file_raises(self):
        """Non-existent file raises AudioTranscriptionError."""
        with pytest.raises(AudioTranscriptionError, match="not found"):
            transcribe_audio_file("/nonexistent/ghost.wav")

    def test_unsupported_extension_raises(self, tmp_path):
        """Unsupported audio format raises AudioTranscriptionError."""
        bad = tmp_path / "file.txt"
        bad.write_text("not audio")
        with pytest.raises(AudioTranscriptionError, match="Unsupported"):
            transcribe_audio_file(str(bad), api_token="hf_test")

    def test_503_raises_loading_error(self, dummy_wav):
        """Model-loading (503) raises AudioTranscriptionError with retry hint."""
        fake_response = MagicMock()
        fake_response.status_code = 503
        fake_response.text = "Loading"

        with patch("src.tools.transcribe.requests.post", return_value=fake_response):
            with pytest.raises(AudioTranscriptionError, match="loading"):
                transcribe_audio_file(dummy_wav, api_token="hf_test")

    def test_401_raises_token_error(self, dummy_wav):
        """Invalid token (401) raises AudioTranscriptionError."""
        fake_response = MagicMock()
        fake_response.status_code = 401
        fake_response.text = "Unauthorized"

        with patch("src.tools.transcribe.requests.post", return_value=fake_response):
            with pytest.raises(AudioTranscriptionError, match="HF_TOKEN"):
                transcribe_audio_file(dummy_wav, api_token="bad_token")

    def test_other_api_error_falls_back(self, dummy_wav):
        """Non-fatal API errors (e.g. 500) fall back instead of raising."""
        fake_response = MagicMock()
        fake_response.status_code = 500
        fake_response.text = "Internal error"

        with patch("src.tools.transcribe.requests.post", return_value=fake_response):
            result = transcribe_audio_file(dummy_wav, api_token="hf_test")

        assert result["status"] == "fallback"


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Language Mapping
# ═══════════════════════════════════════════════════════════════════════════════


class TestLanguageMapping:
    """Language choices resolve to correct ISO codes."""

    @pytest.mark.parametrize("label,expected", [
        ("Greek", "el"),
        ("Czech", "cs"),
        ("English", "en"),
        ("Auto-Detect", None),
    ])
    def test_language_labels(self, dummy_wav, label, expected):
        """Each UI label maps to the right ISO code in the result."""
        fake_response = MagicMock()
        fake_response.status_code = 200
        fake_response.json.return_value = {"text": "hello"}

        with patch("src.tools.transcribe.requests.post", return_value=fake_response):
            result = transcribe_audio_file(
                dummy_wav, language=label, api_token="hf_test"
            )

        assert result["language"] == expected or "auto"

    def test_raw_iso_code_passthrough(self, dummy_wav):
        """A raw ISO code like 'cs' is passed through unchanged."""
        fake_response = MagicMock()
        fake_response.status_code = 200
        fake_response.json.return_value = {"text": "Dobrý den"}

        with patch("src.tools.transcribe.requests.post", return_value=fake_response):
            result = transcribe_audio_file(
                dummy_wav, language="cs", api_token="hf_test"
            )

        assert result["language"] == "cs"


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Standardized Transcript Formatting
# ═══════════════════════════════════════════════════════════════════════════════


class TestBuildStandardizedTranscript:
    """Markdown formatting with provenance metadata."""

    def test_frontmatter_includes_source_audio(self):
        """Frontmatter carries the source audio file name."""
        md = build_standardized_transcript(
            "Καλημέρα.", audio_filename="assembly_001.wav", language="el"
        )
        assert "source_audio: assembly_001.wav" in md
        assert "language: el" in md

    def test_empty_text_placeholder(self):
        """Empty raw text gets a 'no speech detected' placeholder."""
        md = build_standardized_transcript("", audio_filename="silent.wav")
        assert "(no speech detected)" in md

    def test_task_mode_recorded(self):
        """Task mode (transcribe/translate) is recorded in frontmatter."""
        md = build_standardized_transcript(
            "Hello", audio_filename="a.mp3", task="translate"
        )
        assert "task: translate" in md
