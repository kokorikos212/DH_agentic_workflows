#!/usr/bin/env python
"""Live probe for the scanned-page OCR fallback in the parliament pipeline.

Not part of the offline pytest suite. It answers one question the fixtures
cannot: does the operator's real Hugging Face key actually transcribe a real
scanned page through the production call path?

What it verifies
----------------
1. The July 2015 fixture still hashes to the recorded digest and its 24
   scanned pages are detected by the real ``pdftotext`` output.
2. Page 11 rasterises through the real ``pdftoppm`` binary to a real JPEG.
3. ``pdf_ocr.hf_ocr_page`` reaches Hugging Face with the vault token. A
   successful transcription is required for the run to pass; an account-level
   refusal (HTTP 401/402) is recorded as a blocker, never as success.
4. Negative paths: a user with no token gets one deliberate warning and no
   work, and an invalid token is classified as an auth failure that stops the
   run instead of being retried page by page.

Run:
    venv/bin/python scripts/e2e_live_parliament_ocr.py
    venv/bin/python scripts/e2e_live_parliament_ocr.py --skip-auth-probe

The 2026-10-27 run reached ``Qwen/Qwen2.5-VL-72B-Instruct`` through
``ovhcloud`` and was refused with HTTP 402: the account has no inference
credits. The renderer, page detection, caching and failure classification
all worked; only the paid inference call is blocked. That result is reported
as a blocker, and the script exits non-zero.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds the engine roots and loads talos_src

from talos_src.core.parliament import pdf_ocr  # noqa: E402

USER = "Panos"
STAMP = time.strftime("%Y%m%d-%H%M%S")
FIXTURE = (PROJECT_ROOT / "tests" / "fixtures" / "parliament" /
           "es20150715.pdf")
EXPECTED_SHA = ("55EA6E62716047A3B39115E6D324BC58159ACB8BB585B8ABEFA498716E799"
                "B7F")
PROBE_PAGE = 11


class Report:
    def __init__(self) -> None:
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.checks: List[Dict[str, Any]] = []
        self.phases: Dict[str, Any] = {}

    def check(self, name: str, condition: bool, detail: Any = "") -> None:
        self.checks.append({"name": name, "ok": bool(condition),
                            "detail": detail})
        print(("PASS  " if condition else "FAIL  ") + name +
              (f"  [{detail}]" if detail else ""))

    def note(self, phase: str, **values: Any) -> None:
        self.phases.setdefault(phase, {}).update(values)
        print(f"NOTE  {phase}: " + json.dumps(values, default=str)[:800])

    def write(self) -> None:
        path = (PROJECT_ROOT / "data" / "users" / USER /
                f"live_e2e_parliament_ocr_{STAMP}.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "started_at": self.started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "passed": all(item["ok"] for item in self.checks),
            "checks": self.checks,
            "phases": self.phases,
        }, indent=2, default=str), encoding="utf-8")
        print(f"\nReport: {path}")


REPORT = Report()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _july_pages() -> List[str]:
    import subprocess

    raw = subprocess.run(
        ["pdftotext", "-layout", "-enc", "UTF-8", str(FIXTURE), "-"],
        capture_output=True, check=True).stdout.decode("utf-8", "replace")
    return pdf_ocr.split_pages(raw)


def _mask(token: str) -> str:
    if not token:
        return ""
    return token[:4] + "…" + token[-4:] if len(token) > 12 else "…"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-auth-probe", action="store_true",
                        help="skip the deliberately invalid-token call")
    args = parser.parse_args()

    print(f"Live parliament OCR E2E — user={USER}")

    # -- 1. fixture and page detection -------------------------------------
    print("\n[1] Fixture and scanned-page detection")
    REPORT.check("fixture exists", FIXTURE.is_file(), str(FIXTURE))
    if not FIXTURE.is_file():
        REPORT.write()
        return 1
    sha = _sha256(FIXTURE)
    REPORT.note("fixture", sha256=sha, bytes=FIXTURE.stat().st_size,
                expected_sha256=EXPECTED_SHA)
    REPORT.check("fixture matches the recorded digest", sha == EXPECTED_SHA,
                 sha)
    pages = _july_pages()
    flagged = pdf_ocr.pages_needing_ocr(pages)
    REPORT.check("pdf has 63 pages", len(pages) == 63, len(pages))
    REPORT.check("24 scanned pages detected", len(flagged) == 24, flagged)
    REPORT.check("page 11 is scanned", PROBE_PAGE in flagged, flagged)

    # -- 2. real rasterisation ---------------------------------------------
    print("\n[2] Real pdftoppm rasterisation")
    render_dir = PROJECT_ROOT / "data" / "users" / USER / "_ocr_probe"
    render_dir.mkdir(parents=True, exist_ok=True)
    image = pdf_ocr.render_page(FIXTURE, PROBE_PAGE, render_dir)
    jpeg = image.read_bytes()
    REPORT.note("render", path=str(image), bytes=len(jpeg),
                magic=jpeg[:3].hex())
    REPORT.check("rendered file is a JPEG", jpeg[:3] == b"\xff\xd8\xff")
    REPORT.check("rendered page is substantial", len(jpeg) > 50_000,
                 len(jpeg))

    # -- 3. the live Hugging Face call -------------------------------------
    print("\n[3] Live Hugging Face transcription")
    from src.auth_keys import resolve_api_key  # Digital_Humanities

    token = resolve_api_key(USER, "HF_TOKEN") or os.getenv("HF_TOKEN", "")
    REPORT.check("a Hugging Face token is configured", bool(token),
                 _mask(token))
    live_text = ""
    live_error = ""
    if token:
        try:
            live_text = pdf_ocr.hf_ocr_page(image, PROBE_PAGE, user_id=USER)
        except pdf_ocr.PdfOcrUnavailable as exc:
            live_error = f"unavailable: {exc}"
        except pdf_ocr.PdfOcrError as exc:
            live_error = f"page error: {exc}"
        except Exception as exc:  # noqa: BLE001 — record, never hide
            live_error = f"unexpected {type(exc).__name__}: {exc}"
    REPORT.note("live_ocr", page=PROBE_PAGE, chars=len(live_text),
                sample=live_text[:200], error=live_error[:500])
    REPORT.check("live OCR returned text", bool(live_text.strip()), live_text[:120])

    # -- 4. deliberate failure paths ---------------------------------------
    print("\n[4] Negative paths")
    no_token_user = "ocr_probe_no_such_user"
    import tempfile

    saved_env = {name: os.environ.pop(name, None)
                 for name in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN")}
    try:
        from src.config import config
        saved_config = (config.hf_token, config.llm_api_key)
        config.hf_token = ""
        config.llm_api_key = ""
        try:
            with tempfile.TemporaryDirectory(prefix="ocr-probe-") as tmp:
                result = pdf_ocr.fill_scanned_pages(
                    FIXTURE, pages, user_id=no_token_user,
                    cache_dir=Path(tmp) / "ocr")
            REPORT.check("token-less run OCRs nothing", result.ocr_pages == (),
                         result.ocr_pages)
            REPORT.check("token-less run reports every scanned page skipped",
                         len(result.skipped_pages) == 24,
                         len(result.skipped_pages))
            REPORT.check(
                "token-less run gives one deliberate HF_TOKEN warning",
                len(result.warnings) == 1 and "HF_TOKEN" in result.warnings[0],
                result.warnings)
        finally:
            config.hf_token, config.llm_api_key = saved_config
    finally:
        for name, value in saved_env.items():
            if value is not None:
                os.environ[name] = value

    if not args.skip_auth_probe:
        from src.tools.transcription import (  # Digital_Humanities
            OcrError,
            transcribe_document_image,
        )
        invalid_token = "hf_invalid_probe_token_0000000000000000000000000"
        try:
            transcribe_document_image(
                str(image), target_language="Original", api_key=invalid_token,
                raise_on_failure=True)
            REPORT.check("invalid token is refused", False,
                         "the call unexpectedly succeeded")
        except OcrError as exc:
            REPORT.note("invalid_token", reason=exc.reason,
                        message=str(exc)[:300])
            REPORT.check(
                "invalid token is classified as an auth failure",
                exc.reason == "auth", exc.reason)

    REPORT.write()
    passed = all(item["ok"] for item in REPORT.checks)
    if not passed:
        print("\nRESULT: blocked or failed — see the FAIL line(s) above.")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
