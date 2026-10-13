"""
Image transcription ingestion — converts image files and PDF scans to plain text
with optional Greek/English translation via Hugging Face Inference API.

[VENDORED PATCH] Failure classification + model fallback chain.  The original
returned one blanket "Configure HF_TOKEN" notice for every failure mode, which
made an exhausted-credit account (HTTP 402) indistinguishable from a missing
token.  ``raise_on_failure`` was also added so the host application can turn a
failed OCR into a real error instead of counting the notice as a transcript.
See docs/VENDORED.md.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Dict, Optional


class OcrError(RuntimeError):
    """VLM OCR could not run — missing token, exhausted credits, provider failure.

    ``reason`` is a stable machine-readable code so callers stop string-matching
    the notice text; the exception message is the human sentence.  Both are
    produced in one place (:func:`_classify_hf_error`) so the raised error and
    the returned notice can never disagree.
    """

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


#: Human sentence per reason.  Kept here so the notice and the exception text
#: stay in step.
_REASON_MESSAGES: Dict[str, str] = {
    "credits_exhausted": (
        "the Hugging Face account has no inference credits left "
        "(HTTP 402 Payment Required) — top up or subscribe to PRO at "
        "https://huggingface.co/settings/billing"
    ),
    "auth": (
        "the Hugging Face token was rejected (HTTP 401/403) — check that "
        "HF_TOKEN is valid and has Inference Providers permission"
    ),
    "not_configured": (
        "no Hugging Face token is configured — set HF_TOKEN in .env"
    ),
    "no_provider": (
        "no inference provider currently serves the configured VLM models — "
        "set BYTEZ_VL_MODEL to a model that does"
    ),
    "rate_limited": (
        "the Hugging Face inference API rate-limited this run (HTTP 429) — "
        "retry shortly"
    ),
    "not_found": "the file does not exist",
    "unknown": "the Hugging Face inference call failed",
}

#: Reasons that are properties of the account, not of the model.  Trying the
#: remaining fallback models cannot help, so the chain stops at the first one.
_ACCOUNT_LEVEL = frozenset({"credits_exhausted", "auth"})


def _classify_hf_error(exc: BaseException) -> OcrError:
    """Map an exception from the HF inference call to a coded :class:`OcrError`.

    The HTTP status is read off the response when the client attached one,
    which is authoritative; substring matching is only a fallback for the
    exceptions that carry no response object at all.
    """
    status = getattr(getattr(exc, "response", None), "status_code", None)

    if status == 402:
        reason = "credits_exhausted"
    elif status in (401, 403):
        reason = "auth"
    elif status == 429:
        reason = "rate_limited"
    elif status == 404 or isinstance(exc, StopIteration):
        # The HF router raises a bare StopIteration when no provider hosts the
        # requested model — a per-model problem, so the chain continues.
        reason = "no_provider"
    else:
        text = str(exc)
        if "402" in text or "Payment Required" in text or "remaining credits" in text:
            reason = "credits_exhausted"
        elif "401" in text or "403" in text:
            reason = "auth"
        elif "429" in text:
            reason = "rate_limited"
        else:
            reason = "unknown"
    return OcrError(reason, _REASON_MESSAGES[reason])


def _notice(filename: str, err: OcrError) -> str:
    """The non-raising failure string.  Keeps the ``[OCR Notice]`` prefix its
    callers and tests match on, but names the real cause."""
    return f"[OCR Notice] File '{filename}' received, but OCR could not run: {err}"


def transcribe_document_image(
    image_path: str,
    target_language: str = "Original",
    user_id: Optional[str] = None,
    api_key: Optional[str] = None,
    raise_on_failure: bool = False,
) -> str:
    """Extract text from a document image or PDF scan via HF VLM.

    Parameters
    ----------
    image_path:
        Path to the image/PDF file.
    target_language:
        ``"Original"`` (default), ``"Translate to English"``, or
        ``"Translate to Greek"``.
    user_id:
        Active user for key resolution (user-saved → env → config).
    api_key:
        Explicit HF token (overrides resolution).
    raise_on_failure:
        When false (the default) a failed OCR returns a human-readable
        ``[OCR Notice] …`` string, which is what the standalone engine and its
        CLI expect.  When true it raises :class:`OcrError` instead, so a host
        application can distinguish "no text came back" from "here is text"
        without parsing the notice.

    Returns
    -------
    Extracted text, or (unless ``raise_on_failure``) a notice string.

    Raises
    ------
    OcrError
        Only when ``raise_on_failure`` is set.
    """
    p = Path(image_path)
    if not p.exists():
        err = OcrError("not_found", _REASON_MESSAGES["not_found"])
        if raise_on_failure:
            raise err
        return f"Error: {err}."

    suffix = p.suffix.lower()

    # Plain text / markdown → pass through
    if suffix in (".txt", ".md"):
        try:
            return p.read_text(encoding="utf-8")
        except Exception as exc:
            error = OcrError("unknown", f"the text file could not be read ({exc})")
            if raise_on_failure:
                raise error
            return f"Error reading text file: {exc}"

    # Build prompt
    prompt = (
        "Transcribe all text from this document image accurately. "
        "Return ONLY the raw transcribed text. Do NOT add any introduction, "
        "commentary, headers, footers, markdown formatting, or any text "
        "that is not present in the original document."
    )
    if target_language == "Translate to English":
        prompt += " Translate the extracted text into English."
    elif target_language == "Translate to Greek":
        prompt += " Translate the extracted text into Greek."

    # Resolve HF token
    from src.auth_keys import resolve_api_key
    from src.config import config as _cfg

    token = (
        api_key
        or (resolve_api_key(user_id, "HF_TOKEN") if user_id else "")
        or _cfg.hf_token
    )
    if not token:
        token = _cfg.llm_api_key  # fallback: try LLM key

    hf_error: Optional[OcrError] = None

    if token:
        try:
            import time as _time
            from huggingface_hub import InferenceClient

            with open(p, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")
            ext = suffix.lstrip(".").replace("jpeg", "jpg")
            data_uri = f"data:image/{ext};base64,{img_b64}"

            client = InferenceClient(api_key=token)

            # Primary model first, then the configured fallbacks, deduplicated
            # so a model listed twice is not paid for twice.
            models = [m for m in dict.fromkeys(
                [_cfg.vl_model, *_cfg.vlm_fallback_models]) if m]

            account_error: Optional[OcrError] = None
            for model in models:
                # Retry with exponential backoff for HF rate limits (429).
                max_retries, delay = 3, 2.0
                for attempt in range(max_retries):
                    try:
                        completion = client.chat.completions.create(
                            model=model,
                            messages=[{
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": prompt},
                                    {"type": "image_url", "image_url": {"url": data_uri}},
                                ],
                            }],
                            max_tokens=2000,
                        )
                        return completion.choices[0].message.content or ""
                    except Exception as exc:
                        err = _classify_hf_error(exc)
                        if err.reason == "rate_limited" and attempt < max_retries - 1:
                            print(f"[Info] HF rate limited (429) on {model}, "
                                  f"retrying in {delay}s...")
                            _time.sleep(delay)
                            delay *= 2
                            continue
                        if err.reason in _ACCOUNT_LEVEL:
                            account_error = err
                        else:
                            hf_error = err
                        break
                # An account-level failure is not model-specific — every
                # remaining model would fail the same way, so stop instead of
                # multiplying the latency of an already-failed request.
                if account_error:
                    break
            # Prefer the account-level cause for reporting: it is the one the
            # operator has to act on, and a later per-model "no provider" must
            # not mask it.
            hf_error = account_error or hf_error
        except Exception as exc:
            hf_error = _classify_hf_error(exc)
            print(f"[Warning] HF VLM API failed: {exc}")

    # PDF → try pdftotext if available.  This runs even after a VLM failure
    # because for a text-layer PDF it is a legitimate success path, not a
    # consolation prize.
    if suffix == ".pdf":
        try:
            import subprocess
            result = subprocess.run(
                ["pdftotext", "-layout", str(p), "-"],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
        except Exception:
            pass

    if hf_error is None:
        hf_error = OcrError("not_configured", _REASON_MESSAGES["not_configured"])

    if raise_on_failure:
        raise hf_error
    return _notice(p.name, hf_error)
