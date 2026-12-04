"""Audio → text: Whisper ASR agent tool.

Sandboxed to the user's project; the transcript is persisted as Markdown in
the project's documents/ folder and returned to the LLM.  The ASR itself goes
through the ingestion funnel, so the agent uses the same Whisper model as the
platform's entry point (Whisper Large V3 by default).
"""

import logging
from pathlib import Path

from pydantic import BaseModel, Field

from ...ingestion.service import transcribe_local_audio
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
        logger.info("[agent] transcribe_audio tool: %s (language=%s)",
                    target, language)
        # The ingestion funnel resolves the checkpoint (Whisper Large V3 by
        # default) and maps language labels to ISO codes.
        asr = transcribe_local_audio(str(target), language)
        if not asr.get("ok"):
            return f"Error: {asr.get('error', 'transcription failed')}"
        text = asr.get("text", "")
        saved = save_transcribed_document(user, project, target.stem, text)
        logger.info("[agent] transcript persisted: %s", saved)
        return (f"Transcription complete ({len(text)} chars, "
                f"Whisper {asr.get('model', 'unknown')}). {saved}.\n\n"
                f"Transcript:\n{text[:3000]}")
