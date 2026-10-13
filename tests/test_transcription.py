"""
Transcription tests — image-to-text and document saving.

The failure-classification tests below run against a fake
``huggingface_hub.InferenceClient`` (patched on the module, which is the
binding point because ``transcription`` imports it lazily at call time). The
two "no key" tests that predate that fake are pinned to a keyless config, so
they cannot silently start making live calls when ``.env`` happens to be
loaded into the shared config singleton by another test module.
"""

import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config import config

PNG_BYTES = b"\x89PNG\r\n\x1a\n"


def _png(tmp_path: Path, name: str = "scan.png") -> Path:
    p = tmp_path / name
    p.write_bytes(PNG_BYTES)
    return p


def _http_error(status_code: int, message: str = "") -> Exception:
    """Stand-in for ``HfHubHTTPError``, which carries a ``response``."""
    exc = Exception(message or f"HTTP {status_code}")
    exc.response = SimpleNamespace(status_code=status_code)
    return exc


def _install_fake_client(monkeypatch, outcomes, models=None, calls=None):
    """Patch ``huggingface_hub.InferenceClient`` with an offline stand-in.

    ``outcomes`` is consumed in call order: a ``str`` is returned as the
    completion body, an exception instance is raised. ``calls`` collects the
    model ids actually requested, which is how the fallback-order and
    short-circuit tests observe the chain.
    """
    import huggingface_hub

    calls = [] if calls is None else calls
    queue = list(outcomes)

    class _Completions:
        def create(self, model, messages, max_tokens):
            calls.append(model)
            item = queue.pop(0) if queue else ""
            if isinstance(item, BaseException):
                raise item
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=item))])

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            self.chat = SimpleNamespace(completions=_Completions())

    monkeypatch.setattr(huggingface_hub, "InferenceClient", _FakeClient)
    if models is not None:
        monkeypatch.setattr(config, "vl_model", models[0])
        monkeypatch.setattr(config, "vlm_fallback_models", list(models[1:]))
    return calls


@pytest.fixture
def keyless(monkeypatch):
    """A config with no HF token anywhere, so nothing can reach the network."""
    monkeypatch.setattr(config, "hf_token", "")
    monkeypatch.setattr(config, "llm_api_key", "")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)


class TestTranscription:
    def test_text_file_passthrough(self):
        from src.tools.transcription import transcribe_document_image
        with tempfile.NamedTemporaryFile(suffix=".txt", mode="w", delete=False) as f:
            f.write("Hello world")
            tmp = f.name
        try:
            result = transcribe_document_image(tmp)
            assert "Hello world" in result
        finally:
            Path(tmp).unlink(missing_ok=True)

    def test_missing_file_returns_error(self):
        from src.tools.transcription import transcribe_document_image
        result = transcribe_document_image("/nonexistent/file.png")
        assert "Error" in result

    def test_image_without_api_key(self, keyless):
        from src.tools.transcription import transcribe_document_image
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(PNG_BYTES)
            tmp = f.name
        try:
            result = transcribe_document_image(tmp)
            assert "OCR Notice" in result or "Notice" in result
        finally:
            Path(tmp).unlink(missing_ok=True)

    def test_resolves_user_saved_key(self):
        """User-scoped BYTEZ_API_KEY is resolved via resolve_api_key."""
        from src.auth_keys import save_user_keys, resolve_api_key

        save_user_keys("ocr_test_user", {"BYTEZ_API_KEY": "sk-test-bytez-123"})
        result = resolve_api_key("ocr_test_user", "BYTEZ_API_KEY")
        assert result == "sk-test-bytez-123"
        from src.auth_keys import get_user_settings_path
        sf = get_user_settings_path("ocr_test_user")
        sf.unlink(missing_ok=True)

    def test_translate_prompt_included(self, keyless):
        from src.tools.transcription import transcribe_document_image
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(PNG_BYTES)
            tmp = f.name
        try:
            result = transcribe_document_image(tmp, target_language="Translate to English")
            # Without API key, still shows OCR Notice
            assert "OCR Notice" in result or "Notice" in result
        finally:
            Path(tmp).unlink(missing_ok=True)


class TestOcrFailureReporting:
    """The notice must name the real cause — see docs/VENDORED.md.

    An exhausted-credit account (HTTP 402) used to be reported as a missing
    token, which sent the operator looking in the wrong place entirely.
    """

    def test_credits_exhausted_notice_is_truthful(self, monkeypatch, tmp_path):
        from src.tools.transcription import transcribe_document_image
        _install_fake_client(
            monkeypatch,
            [_http_error(402, "402 Client Error: Payment Required")],
            models=["primary/model"])

        result = transcribe_document_image(str(_png(tmp_path)),
                                           api_key="hf-test")

        assert "OCR Notice" in result
        assert "402" in result or "credits" in result
        assert "Configure HF_TOKEN" not in result

    def test_raise_on_failure_raises_coded_error(self, monkeypatch, tmp_path):
        from src.tools.transcription import OcrError, transcribe_document_image
        _install_fake_client(
            monkeypatch,
            [_http_error(402, "no remaining credits")],
            models=["primary/model"])

        with pytest.raises(OcrError) as info:
            transcribe_document_image(str(_png(tmp_path)), api_key="hf-test",
                                      raise_on_failure=True)
        assert info.value.reason == "credits_exhausted"

    def test_auth_failure_is_distinguished(self, monkeypatch, tmp_path):
        from src.tools.transcription import OcrError, transcribe_document_image
        _install_fake_client(
            monkeypatch,
            [_http_error(401, "401 Client Error: Unauthorized")],
            models=["primary/model"])

        with pytest.raises(OcrError) as info:
            transcribe_document_image(str(_png(tmp_path)), api_key="hf-test",
                                      raise_on_failure=True)
        assert info.value.reason == "auth"

    def test_model_fallback_chain(self, monkeypatch, tmp_path):
        """A model no provider serves falls through to the next candidate."""
        from src.tools.transcription import transcribe_document_image
        calls = _install_fake_client(
            monkeypatch,
            [StopIteration(), "SECOND MODEL TEXT"],
            models=["primary/model", "fallback/one", "fallback/two"])

        result = transcribe_document_image(str(_png(tmp_path)),
                                           api_key="hf-test")

        assert result == "SECOND MODEL TEXT"
        assert calls == ["primary/model", "fallback/one"]

    def test_account_error_short_circuits_chain(self, monkeypatch, tmp_path):
        """402 is not model-specific, so the chain must not burn extra calls."""
        from src.tools.transcription import transcribe_document_image
        calls = _install_fake_client(
            monkeypatch,
            [_http_error(402, "no remaining credits")],
            models=["primary/model", "fallback/one", "fallback/two"])

        transcribe_document_image(str(_png(tmp_path)), api_key="hf-test")

        assert calls == ["primary/model"], "account error must stop the chain"

    def test_account_error_not_masked_by_later_no_provider(
            self, monkeypatch, tmp_path):
        """The reportable cause is the account error, not a per-model miss."""
        from src.tools.transcription import OcrError, transcribe_document_image
        _install_fake_client(
            monkeypatch,
            [_http_error(402, "no remaining credits"), StopIteration()],
            models=["primary/model", "fallback/one"])

        with pytest.raises(OcrError) as info:
            transcribe_document_image(str(_png(tmp_path)), api_key="hf-test",
                                      raise_on_failure=True)
        assert info.value.reason == "credits_exhausted"

    def test_duplicate_models_are_deduplicated(self, monkeypatch, tmp_path):
        from src.tools.transcription import transcribe_document_image
        calls = _install_fake_client(
            monkeypatch, ["TEXT"],
            models=["same/model", "same/model", "same/model"])

        transcribe_document_image(str(_png(tmp_path)), api_key="hf-test")

        assert calls == ["same/model"]

    def test_pdf_pdftotext_still_wins_when_vlm_fails(self, monkeypatch, tmp_path):
        """A text-layer PDF is a legitimate success, not a consolation prize."""
        from src.tools.transcription import transcribe_document_image
        _install_fake_client(
            monkeypatch,
            [_http_error(402, "no remaining credits")],
            models=["primary/model"])
        monkeypatch.setattr(
            "subprocess.run",
            lambda *a, **k: SimpleNamespace(returncode=0, stdout="pdf body\n"))

        result = transcribe_document_image(str(_png(tmp_path, "doc.pdf")),
                                           api_key="hf-test")
        assert result == "pdf body"

    def test_not_configured_notice_mentions_configuration(self, keyless, tmp_path):
        from src.tools.transcription import OcrError, transcribe_document_image
        result = transcribe_document_image(str(_png(tmp_path)))
        assert "OCR Notice" in result
        assert "HF_TOKEN" in result

        with pytest.raises(OcrError) as info:
            transcribe_document_image(str(_png(tmp_path)), raise_on_failure=True)
        assert info.value.reason == "not_configured"


class TestTranscribedDocumentSave:
    def test_saves_md_to_project(self):
        from src.ingestion import save_transcribed_document

        result = save_transcribed_document("ocr_user", "ocr_proj", "scan.png", "Transcribed content.")
        assert "Successfully saved" in result
        doc_dir = config.project_root / "data" / "users" / "ocr_user" / "projects" / "ocr_proj" / "documents"
        saved = doc_dir / "scan_transcript.md"
        assert saved.exists()
        assert "Transcribed content." in saved.read_text()
        shutil.rmtree(config.project_root / "data" / "users" / "ocr_user", ignore_errors=True)

    def test_empty_content_returns_error(self):
        from src.ingestion import save_transcribed_document
        result = save_transcribed_document("u", "p", "file.png", "")
        assert "Error" in result
