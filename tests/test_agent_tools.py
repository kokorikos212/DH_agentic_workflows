"""Unit tests for the studio agent tool registry.

Covers schema generation (no schema drift), sandbox path-traversal
rejection, and validated dispatch with mocked engines. Importing ``app``
binds the sibling engine roots, so the engine modules are patchable.
"""

import sys
from pathlib import Path
from unittest import mock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds Digital_Humanities / yt-media-pipeline paths
from app import talos_src  # noqa: E402

# Ensure the engine modules the tools import lazily are loaded (patchable).
import core.audio  # noqa: E402,F401  — yt-media-pipeline
import src.config  # noqa: E402,F401  — Digital_Humanities (resolve_project_dir)
import src.ingestion  # noqa: E402,F401  — Digital_Humanities (save_transcribed_document)

REGISTRY = talos_src.core.agent.registry.TOOL_REGISTRY


def test_all_tools_emit_valid_openai_schemas():
    for tool in REGISTRY._tools.values():
        spec = tool.to_openai_tool()
        assert spec["type"] == "function"
        fn = spec["function"]
        assert fn["name"] == tool.name
        assert fn["description"]
        params = fn["parameters"]
        assert params.get("type") == "object"
        assert isinstance(params.get("properties", {}), dict)
        # Every required argument must exist in properties (no schema drift).
        for req in params.get("required", []):
            assert req in params["properties"]


def test_transcribe_schema_requires_file_path():
    spec = REGISTRY._tools["transcribe_audio"].to_openai_tool()
    assert spec["function"]["parameters"]["required"] == ["file_path"]


def test_unknown_tool_returns_error():
    out = REGISTRY.dispatch("no_such_tool", "u", "p", {})
    assert out.startswith("Error: Tool 'no_such_tool' not found")


def test_invalid_arguments_rejected_by_schema():
    # Missing required file_path → pydantic validation error string.
    out = REGISTRY.dispatch("transcribe_audio", "u", "p", {"language": "English"})
    assert out.startswith("Error: invalid arguments")


def test_path_traversal_rejected(tmp_path):
    tool = REGISTRY._tools["transcribe_audio"]
    (tmp_path / "input" / "audio").mkdir(parents=True)
    with mock.patch("src.config.resolve_project_dir", return_value=tmp_path):
        out = tool.run("u", "p", file_path="../escape.mp3")
    assert "escapes the project sandbox" in out


def test_missing_file_reports_available_audio(tmp_path):
    tool = REGISTRY._tools["transcribe_audio"]
    (tmp_path / "input" / "audio").mkdir(parents=True)
    (tmp_path / "input" / "audio" / "clip.mp3").write_bytes(b"x")
    with mock.patch("src.config.resolve_project_dir", return_value=tmp_path):
        out = tool.run("u", "p", file_path="input/audio/missing.mp3")
    assert "not found" in out and "clip.mp3" in out


def test_transcribe_dispatches_engine_and_persists(tmp_path):
    tool = REGISTRY._tools["transcribe_audio"]
    (tmp_path / "input" / "audio").mkdir(parents=True)
    (tmp_path / "input" / "audio" / "clip.mp3").write_bytes(b"x")
    with mock.patch("src.config.resolve_project_dir", return_value=tmp_path), \
         mock.patch("src.ingestion.save_transcribed_document",
                    return_value="Successfully saved transcript to /documents/clip_transcript.md"), \
         mock.patch("core.audio.transcribe_audio", return_value="FAKE TRANSCRIPT"):
        out = tool.run("u", "p", file_path="input/audio/clip.mp3", language="English")
    assert "Transcription complete" in out
    assert "FAKE TRANSCRIPT" in out
    assert "clip_transcript.md" in out
