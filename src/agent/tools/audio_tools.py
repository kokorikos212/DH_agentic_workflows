"""Audio → text: Whisper ASR agent tool.

Sandboxed to the user's project; the transcript is persisted as Markdown in
the project's documents/ folder and returned to the LLM.
"""

import logging
from pathlib import Path

from pydantic import BaseModel, Field

from ...services.ingest_service import LANG_MAP
from ..base_tool import BaseAgentTool

logger = logging.getLogger("talos.agent.transcribe")

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}


class TranscribeInput(BaseModel):
    file_path: str = Field(description="Path to the audio file, relative to "
                                       "the project sandbox (e.g. "
                                       "'input/audio/talk.mp3') or absolute "
                                       "inside the sandbox.")
    language: str = Field(default="Auto-Detect",
                          description="'Greek', 'English', 'Czech' or "
                                      "'Auto-Detect'")


class TranscribeAudioTool(BaseAgentTool):
    name = "transcribe_audio"
    description = ("Transcribe an audio file to text with Whisper ASR "
                   "(multilingual: Greek, English, Czech, or auto-detect). "
                   "The transcript is saved as a Markdown document in the "
                   "project's documents/ folder and returned here. Use for "
                   "any audio-to-text request.")
    args_schema = TranscribeInput

    def run(self, user: str, project: str, file_path: str,
            language: str = "Auto-Detect") -> str:
        from core.audio import transcribe_audio  # yt-media-pipeline
        from src.config import resolve_project_dir  # Digital_Humanities
        from src.ingestion import save_transcribed_document  # Digital_Humanities

        sandbox = resolve_project_dir(user, project).resolve()
        given = Path(file_path)
        target = (sandbox / given).resolve() if not given.is_absolute() \
            else given.resolve()
        if not str(target).startswith(str(sandbox)):
            return "Error: path escapes the project sandbox."
        if not target.is_file():
            audio_dir = sandbox / "input" / "audio"
            hint = ""
            if audio_dir.is_dir():
                files = sorted(f.name for f in audio_dir.iterdir() if f.is_file())
                hint = f" Audio files in input/audio/: {files}"
            return f"Error: audio file not found: {file_path}.{hint}"
        if target.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            return f"Error: unsupported audio extension '{target.suffix}'."
        lang = LANG_MAP.get(str(language), "el")
        logger.info("[agent] transcribe_audio tool: %s (language=%s → %s)",
                    target, language, lang)
        text = transcribe_audio(str(target), model_name="base", language=lang)
        saved = save_transcribed_document(user, project, target.stem, text)
        logger.info("[agent] transcript persisted: %s", saved)
        return (f"Transcription complete ({len(text)} chars). {saved}.\n\n"
                f"Transcript:\n{text[:3000]}")
