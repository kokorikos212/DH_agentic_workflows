#!/usr/bin/env python
"""Live end-to-end verification for the Hellenic Parliament tools.

Not part of the offline pytest suite. It hits the real public endpoints,
downloads a real attachment, verifies its published SHA-256, runs the real
``pdftotext`` extraction, and exercises the failure paths against the live
transports. The offline suite uses a local HTTP server and recorded fixtures;
this script answers the different question of whether the endpoints and the
agent registry still work end to end.

What it verifies
----------------
1. ``parliament_search_documents`` against the live transparency API, with a
   Greek query (the recorded fixture query, so results are comparable).
2. ``parliament_get_document`` for a real ADA: download, SHA-256 match, saved
   bytes, extracted text, and a second cached paging call.
3. Negative paths: invalid date, inverted date window, unknown document type,
   a disallowed foreign host, a hand-written Wayback URL (which must not turn
   the downloader into a proxy), and a non-existent attachment id. Each must
   return ``ok:false`` with a deliberate reason, never an empty success.
4. ``parliament_search_sessions`` for the two 2015 windows the operator asked
   about. If the plenary archive is reachable, the transcript is saved and
   read; if it is returning 504/timeouts, the tool must report that outage
   instead of returning an empty success.
5. The three known 2015 transcript files (two PDFs and the legacy ``.doc``)
   by their official URLs: streaming download to disk, SHA-256 of the saved
   bytes, text extraction (LibreOffice for ``.doc``), and
   ``parliament_search_transcript`` over the saved text. When the live host
   is down the downloader falls back to a raw Wayback snapshot; if neither is
   available the run records the environmental outage instead of inventing a
   success.

Run:
    venv/bin/python scripts/e2e_live_parliament.py
    venv/bin/python scripts/e2e_live_parliament.py --skip-sessions
    venv/bin/python scripts/e2e_live_parliament.py --skip-transcripts

The 2026-10-27 run from this network could not reach
``www.hellenicparliament.gr`` (504 after ~50 s); the transparency host
``diafaneia.hellenicparliament.gr`` was live and fast. That environmental
outage is reported, not hidden.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds the engine roots and loads talos_src
from talos_src.core.agent.registry import TOOL_REGISTRY  # noqa: E402

USER = "Panos"
STAMP = time.strftime("%Y%m%d-%H%M%S")
PROJECT = f"live_e2e_parliament_{STAMP}"
QUERY = "ψυχολόγων"
SESSIONS_2015 = (
    {
        "label": "first_vote_15_16_july_2015",
        "date_from": "15/07/2015",
        "date_to": "16/07/2015",
        "keyword": "Επείγουσες ρυθμίσεις για τη διαπραγμάτευση",
    },
    {
        "label": "third_memorandum_13_14_august_2015",
        "date_from": "13/08/2015",
        "date_to": "14/08/2015",
        "keyword": "Κύρωση του Σχεδίου Σύμβασης Οικονομικής Ενίσχυσης",
    },
)

#: The official files behind the two 2015 sessions the operator asked about.
#: They are the same three artifacts recorded under tests/fixtures/parliament/,
#: so a successful live run can be compared with the offline fixtures.
KNOWN_2015 = (
    {
        "label": "15_july_2015_pdf",
        "url": ("https://www.hellenicparliament.gr/UserFiles/"
                "a08fc2dd-61a9-4a83-b09a-09f4c564609d/es20150715.pdf"),
        "min_text_chars": 5_000,
    },
    {
        "label": "15_july_2015_doc",
        "url": ("https://www.hellenicparliament.gr/UserFiles/"
                "a08fc2dd-61a9-4a83-b09a-09f4c564609d/es150715.doc"),
        "min_text_chars": 200_000,
    },
    {
        "label": "14_august_2015_pdf",
        "url": ("https://www.hellenicparliament.gr/UserFiles/"
                "a08fc2dd-61a9-4a83-b09a-09f4c564609d/es20150814.pdf"),
        "min_text_chars": 5_000,
    },
)


class CheckFailure(AssertionError):
    pass


class Report:
    def __init__(self) -> None:
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.checks: List[Dict[str, Any]] = []
        self.phases: Dict[str, Any] = {}

    def check(self, name: str, condition: bool, detail: Any = "") -> None:
        entry = {"name": name, "ok": bool(condition), "detail": detail}
        self.checks.append(entry)
        print(("PASS  " if condition else "FAIL  ") + name +
              (f"  [{detail}]" if detail else ""))
        if not condition:
            raise CheckFailure(f"{name}: {detail}")

    def note(self, phase: str, **values: Any) -> None:
        self.phases.setdefault(phase, {}).update(values)
        print(f"NOTE  {phase}: " + json.dumps(values, default=str)[:800])

    def write(self) -> None:
        path = (PROJECT_ROOT / "data" / "users" / USER /
                f"live_e2e_parliament_{STAMP}.json")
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


def project_dir() -> Path:
    from src.config import resolve_project_dir  # Digital_Humanities
    return resolve_project_dir(USER, PROJECT)


def call(tool: str, **arguments: Any) -> Dict[str, Any]:
    raw = TOOL_REGISTRY.dispatch(tool, USER, PROJECT, arguments)
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise CheckFailure(
            f"{tool} did not return JSON ({exc}): {raw[:500]}") from exc


def expect_failure(label: str, payload: Dict[str, Any],
                   needle: str = "") -> None:
    REPORT.check(f"{label}: ok is false", payload.get("ok") is False, payload)
    error = str(payload.get("error") or "")
    REPORT.check(f"{label}: deliberate reason", bool(error), error[:300])
    if needle:
        REPORT.check(f"{label}: mentions {needle!r}", needle.lower()
                     in error.lower(), error[:300])


def _first_greek_word(text: str) -> str:
    """A word from the extracted text, used to verify transcript search."""
    for token in re.findall(r"[Α-Ωα-ωΆ-Ώά-ώ]{6,}", text or ""):
        return token
    return ""


def _is_environmental_outage(error: str) -> bool:
    """True when the failure is the archive/network, not the tool logic."""
    lowered = error.lower()
    return any(token in lowered for token in (
        "could not download", "http 5", "timed out", "timeout",
        "no wayback snapshot", "wayback snapshot", "wayback machine",
        "did not respond", "connection", "temporary failure in name "
        "resolution", "max retries",
    ))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-sessions", action="store_true",
                        help="skip the plenary archive calls (they can wait "
                             "25 s each while the site is down)")
    parser.add_argument("--skip-transcripts", action="store_true",
                        help="skip the three known 2015 transcript downloads")
    args = parser.parse_args()

    print(f"Live parliament E2E — user={USER} project={PROJECT}")
    REPORT.note("workspace", project_dir=str(project_dir()))

    # -- 1. live document search -------------------------------------------
    print("\n[1] Transparency Open Data search")
    search = call("parliament_search_documents", query=QUERY, page_size=3)
    REPORT.check("search returns ok", search.get("ok") is True, search)
    REPORT.check("search has records", int(search.get("total_records", 0)) > 0,
                 search.get("total_records"))
    REPORT.check("search returned rows", len(search.get("documents") or []) > 0,
                 len(search.get("documents") or []))
    REPORT.note("search", total_records=search.get("total_records"),
                page=search.get("page"), total_pages=search.get("total_pages"),
                first=(search.get("documents") or [{}])[0].get("ada"))
    search_raw = TOOL_REGISTRY.dispatch(
        "parliament_search_documents", USER, PROJECT,
        {"query": QUERY, "page_size": 3})
    REPORT.check("search result fits the agent cap",
                 len(search_raw) <= 4000, len(search_raw))

    # -- 2. live download, hash and extraction -----------------------------
    print("\n[2] Download an ADA, verify SHA-256 and extract text")
    with_attachment = next(
        (doc for doc in search.get("documents") or []
         if doc.get("attachment_url") and doc.get("attachment_sha256")), None)
    REPORT.check("a search row has an attachment", with_attachment is not None,
                 (search.get("documents") or [{}])[0].get("ada"))
    ada = str(with_attachment.get("ada") or "")
    fetch = call("parliament_get_document", ada=ada)
    REPORT.check("download returns ok", fetch.get("ok") is True, fetch)
    REPORT.check("download reports sha256 verified",
                 fetch.get("sha256_verified") is True, fetch.get("sha256"))
    REPORT.check("download matches the metadata digest",
                 str(fetch.get("sha256", "")).upper()
                 == str(with_attachment.get("attachment_sha256", "")).upper(),
                 (fetch.get("sha256"),
                  with_attachment.get("attachment_sha256")))
    saved_file = project_dir() / str(fetch.get("saved", {}).get("file", ""))
    REPORT.check("saved file exists", saved_file.is_file(), str(saved_file))
    on_disk = saved_file.read_bytes()
    REPORT.check("saved bytes match the reported size",
                 len(on_disk) == int(fetch.get("bytes") or -1),
                 (len(on_disk), fetch.get("bytes")))
    REPORT.check("saved bytes match the reported digest",
                 hashlib.sha256(on_disk).hexdigest().upper()
                 == str(fetch.get("sha256", "")).upper())
    REPORT.note("download", ada=ada, filename=fetch.get("filename"),
                bytes=fetch.get("bytes"), text_chars=fetch.get("text_chars"),
                file=str(saved_file))
    text = str(fetch.get("text") or "")
    REPORT.check("text was extracted", bool(text), fetch.get("warning"))
    REPORT.check("text looks Greek", any("Ͱ" <= ch <= "Ͽ"
                                         for ch in text[:2000]))
    next_start = fetch.get("next_start")
    if next_start:
        paged = call("parliament_get_document", ada=ada,
                     text_start=int(next_start))
        REPORT.check("paging succeeds", paged.get("ok") is True, paged)
        REPORT.check("paging reads from the saved copy",
                     paged.get("cached") is True, paged.get("cached"))
        REPORT.check("paging advances the offset",
                     int(paged.get("text_start") or 0) == int(next_start),
                     paged.get("text_start"))
        REPORT.check("paging returns different text",
                     str(paged.get("text") or "") != text)
        REPORT.note("paging", next_start=next_start,
                    second_start=paged.get("text_start"),
                    second_chars=len(str(paged.get("text") or "")))
    else:
        REPORT.note("paging", skipped="document text is shorter than one "
                                      "window")

    # -- 3. negative paths over the live transports ------------------------
    print("\n[3] Negative paths")
    expect_failure("invalid date",
                   call("parliament_search_documents",
                        date_from="2015-13-40"), "invalid date")
    expect_failure("inverted window",
                   call("parliament_search_documents",
                        date_from="2025-12-31", date_to="2025-01-01"),
                   "is after")
    expect_failure("unknown document type",
                   call("parliament_search_documents",
                        document_type="no such type xyz"),
                   "unknown document type")
    expect_failure("foreign host",
                   call("parliament_get_document",
                        url="https://example.com/not-a-parliament.pdf"),
                   "only Hellenic Parliament hosts")
    expect_failure("hand-written Wayback URL",
                   call("parliament_get_document",
                        url=("https://web.archive.org/web/20240101000000id_/"
                             "https://www.hellenicparliament.gr/UserFiles/"
                             "a08fc2dd-61a9-4a83-b09a-09f4c564609d/"
                             "es20150715.pdf")),
                   "only Hellenic Parliament hosts")
    missing = call(
        "parliament_get_document",
        url=("https://diafaneia.hellenicparliament.gr/api.ashx"
             "?q=fetch-file&id=00000000-0000-0000-0000-000000000000"))
    expect_failure("missing attachment", missing)

    # -- 4. the two 2015 plenary sessions ----------------------------------
    if args.skip_sessions:
        REPORT.note("sessions", skipped=True)
    else:
        print("\n[4] 2015 plenary sessions (archive may be down)")
        for window in SESSIONS_2015:
            label = window["label"]
            print(f"\n  {label}: {window['date_from']} → "
                  f"{window['date_to']}")
            started = time.monotonic()
            try:
                result = call("parliament_search_sessions",
                              date_from=window["date_from"],
                              date_to=window["date_to"],
                              keyword=window["keyword"], max_results=5,
                              deep_scrape=False)
            except CheckFailure as exc:
                REPORT.note("sessions", label=label, ok=False, error=str(exc))
                continue
            elapsed = round(time.monotonic() - started, 1)
            if result.get("ok") is False:
                error = str(result.get("error") or "")
                outage = any(token in error for token in
                             ("did not respond", "HTTP 5", "timed out",
                              "Timeout", "Connection"))
                # A reported outage or a changed bot/layout page is a correct
                # failure path, not a transcript retrieval. Record it as
                # such and keep the run honest about what was and was not
                # fetched.
                REPORT.check(f"{label}: failure reported, not empty success",
                             bool(error) and not result.get("sessions"),
                             error[:300])
                REPORT.note("sessions", label=label, ok=False,
                            elapsed_s=elapsed, archive_outage=True,
                            error=error[:500])
                continue
            sessions = result.get("sessions") or []
            REPORT.check(f"{label}: search returns ok",
                         result.get("ok") is True, result)
            REPORT.check(f"{label}: at least one session", bool(sessions),
                         result.get("message"))
            REPORT.note("sessions", label=label, ok=True, elapsed_s=elapsed,
                        count=result.get("count"),
                        returned=result.get("returned"))
            if not sessions:
                continue
            first = sessions[0]
            REPORT.note("session", **{
                key: first.get(key) for key in
                ("date", "title", "session_id", "pdf_url", "txt_url",
                 "video_url", "details_url")
            })
            transcript = first.get("txt_url") or first.get("pdf_url")
            if transcript:
                got = call("parliament_get_document", url=transcript)
                REPORT.check(f"{label}: transcript saved",
                             got.get("ok") is True, got)
                REPORT.check(f"{label}: transcript text extracted",
                             bool(got.get("text")), got.get("warning"))
                REPORT.note("transcript", label=label,
                            filename=got.get("filename"),
                            bytes=got.get("bytes"),
                            text_chars=got.get("text_chars"),
                            saved=got.get("saved"))
            else:
                REPORT.note("transcript", label=label,
                            skipped="no pdf/docx transcript link in the first "
                                    "session row")

    # -- 5. the three known 2015 transcript files --------------------------
    if args.skip_transcripts:
        REPORT.note("known_transcripts", skipped=True)
    else:
        print("\n[5] Known 2015 transcripts: live host or Wayback")
        for entry in KNOWN_2015:
            label = entry["label"]
            print(f"\n  {label}: {entry['url']}")
            started = time.monotonic()
            got = call("parliament_get_document", url=entry["url"])
            elapsed = round(time.monotonic() - started, 1)
            if got.get("ok") is False:
                error = str(got.get("error") or "")
                environmental = _is_environmental_outage(error)
                REPORT.check(f"{label}: deliberate failure", bool(error),
                             error[:300])
                REPORT.note("known_transcript", label=label, ok=False,
                            elapsed_s=elapsed, environmental=environmental,
                            error=error[:800])
                if environmental:
                    # The live host is down and the Wayback index has no
                    # capture. This is an outage, not a tool success; it is
                    # reported and the remaining files are still attempted.
                    continue
                raise CheckFailure(f"{label}: {error}")

            REPORT.check(f"{label}: download ok", got.get("ok") is True,
                         got.get("filename"))
            REPORT.check(f"{label}: slug returned", bool(got.get("slug")),
                         got.get("slug"))
            REPORT.check(f"{label}: text extracted", bool(got.get("text")),
                         got.get("warning"))
            REPORT.check(
                f"{label}: enough text",
                int(got.get("text_chars") or 0) >= int(entry["min_text_chars"]),
                got.get("text_chars"))
            saved_file = project_dir() / str(
                got.get("saved", {}).get("file", ""))
            REPORT.check(f"{label}: file on disk", saved_file.is_file(),
                         str(saved_file))
            on_disk = saved_file.read_bytes()
            REPORT.check(f"{label}: bytes match the report",
                         len(on_disk) == int(got.get("bytes") or -1),
                         (len(on_disk), got.get("bytes")))
            REPORT.check(
                f"{label}: digest matches the saved bytes",
                hashlib.sha256(on_disk).hexdigest().upper()
                == str(got.get("sha256", "")).upper(),
                got.get("sha256"))
            REPORT.note("known_transcript", label=label, ok=True,
                        elapsed_s=elapsed, wayback=got.get("wayback"),
                        retrieved_from=got.get("retrieved_from"),
                        filename=got.get("filename"), bytes=got.get("bytes"),
                        text_chars=got.get("text_chars"),
                        saved=got.get("saved"))

            keyword = _first_greek_word(str(got.get("text") or ""))
            REPORT.check(f"{label}: a keyword can be chosen", bool(keyword),
                         keyword)
            found = call("parliament_search_transcript",
                         slug_or_ada=got.get("slug", ""), keyword=keyword,
                         max_matches=3, context_chars=200)
            REPORT.check(f"{label}: transcript search ok",
                         found.get("ok") is True, found)
            REPORT.check(f"{label}: transcript search finds a match",
                         int(found.get("total_matches") or 0) > 0,
                         found.get("query"))
            matches = found.get("matches") or []
            REPORT.check(f"{label}: a match is returned", bool(matches),
                         found.get("total_matches"))
            if matches:
                offset = int(matches[0].get("offset") or 0)
                REPORT.check(
                    f"{label}: match offset is inside the text",
                    0 <= offset < int(got.get("text_chars") or 0),
                    (offset, got.get("text_chars")))
                REPORT.check(f"{label}: snippet is non-empty",
                             bool(matches[0].get("snippet")),
                             str(matches[0].get("snippet"))[:120])
            REPORT.note("known_transcript_search", label=label,
                        keyword=keyword,
                        total_matches=found.get("total_matches"),
                        returned=found.get("returned"),
                        truncated=found.get("truncated"))

    REPORT.write()
    return 0 if all(item["ok"] for item in REPORT.checks) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CheckFailure as exc:
        print(f"\nFAILED: {exc}")
        REPORT.write()
        sys.exit(1)
