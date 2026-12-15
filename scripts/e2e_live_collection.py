#!/usr/bin/env python
"""Live end-to-end verification for the composer-collection workflow.

This script is deliberately NOT part of the offline pytest suite. It hits the
real network and writes real audio files, because the failure mode we are
guarding against is a mocked test suite that reports success while the real
pipeline cannot download anything.

What it verifies
----------------
1. Web research against live Wikipedia/Brave endpoints.
2. Negative paths with real transports: a YouTube 429 (served locally through
   yt-dlp's real HTTP stack), a public HTTP 429, an invalid playlist, and
   SSRF-blocked loopback/metadata URLs.
3. ``start_collection_download`` through the real ToolRegistry and JobManager:
   the worker thread exists, safe-download pauses at 25/50/75 %, files are
   written and hashed, and Continue resumes.
4. Abort at the 25 % checkpoint through the real job-control handler: the
   worker stops, no further files appear, and finished files stay.
5. A missing ffmpeg binary: every track fails deliberately, the job reports
   ``failed`` (not ``completed``), and no wrong-container file is left behind.

Run:
    venv/bin/python scripts/e2e_live_collection.py
    venv/bin/python scripts/e2e_live_collection.py --agent-http

``--agent-http`` additionally drives the real HTTP ``/api/agent`` endpoint
(the server must already be running and restarted with the current code).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots and loads talos_src
import requests  # noqa: E402

from core.utils import find_node_runtime  # noqa: E402
from talos_src.core.agent.registry import TOOL_REGISTRY  # noqa: E402
from talos_src.core.collections import planner  # noqa: E402
from talos_src.core.collections.catalogue import wikipedia_catalogue  # noqa: E402
from talos_src.core.collections.youtube import (  # noqa: E402
    playlist_info,
    search_album_candidates,
)
from talos_src.core.collections.text import human_duration  # noqa: E402
from talos_src.core.ingestion.jobs import (  # noqa: E402
    JOB_MANAGER,
    TERMINAL,
)
from talos_src.routers import ingest as ingest_router  # noqa: E402

#: Default to the operator's own user so the Brave/DeepSeek keys in their
#: vault are exercised; every phase uses its own `live_e2e_*` project, so no
#: real workspace is touched. Override with --user.
USER = "Panos"
COMPOSER = "E2E Verification"
DEFAULT_PLAYLIST = ("https://www.youtube.com/playlist?list="
                    "PLH6iEK5jPhY1FK_JTPeSLe84hrcVwTfly")
SAFE_PERCENTS = (25, 50, 75)
STAMP = time.strftime("%Y%m%d-%H%M%S")


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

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

    def fail(self, name: str, detail: Any = "") -> None:
        """Record a failure without raising (used to keep later phases running)."""
        self.checks.append({"name": name, "ok": False, "detail": str(detail)})
        print("FAIL  " + name + (f"  [{detail}]" if detail else ""))

    def note(self, phase: str, **values: Any) -> None:
        self.phases.setdefault(phase, {}).update(values)
        print(f"NOTE  {phase}: " + json.dumps(values, default=str)[:500])

    def write(self) -> None:
        path = (PROJECT_ROOT / "data" / "users" / USER /
                f"live_e2e_report_{STAMP}.json")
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


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def project_dir(project: str) -> Path:
    from src.config import resolve_project_dir  # Digital_Humanities
    return resolve_project_dir(USER, project)


def parse_tool_json(raw: str) -> Dict[str, Any]:
    try:
        return json.loads(raw)
    except Exception as exc:
        raise CheckFailure(f"tool did not return JSON: {raw[:500]!r}") from exc


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ffprobe_duration(path: Path) -> Optional[float]:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, timeout=30)
        return float(result.stdout.strip()) if result.stdout.strip() else None
    except Exception:
        return None


def media_files(root: Path, fmt: str = "mp3") -> List[Path]:
    return sorted(path for path in root.rglob(f"*.{fmt}") if path.is_file())


def file_evidence(root: Path, fmt: str = "mp3") -> List[Dict[str, Any]]:
    evidence = []
    for path in media_files(root, fmt):
        evidence.append({
            "path": str(path),
            "relative": str(path.relative_to(root)),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "duration": ffprobe_duration(path),
        })
    return evidence


def wait_for_state(state: Any, predicate, timeout: float,
                   description: str) -> Dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        snapshot = state.snapshot()
        if predicate(snapshot):
            return snapshot
        if snapshot["status"] in TERMINAL:
            raise CheckFailure(
                f"{description}: job became {snapshot['status']} first "
                f"(logs={snapshot['logs'][-6:]})")
        time.sleep(0.2)
    raise CheckFailure(f"timed out after {timeout:.0f}s waiting for {description}")


def save_test_plan(project: str, playlist_url: str) -> Dict[str, Any]:
    """Enumerate the live playlist and store an approved-looking plan."""
    info = playlist_info(playlist_url, max_items=1_000_000)
    tracks = [track for track in info.get("tracks", [])
              if track.get("url") or track.get("video_id")]
    if not 4 <= len(tracks) <= 30:
        raise CheckFailure(
            f"verification playlist has {len(tracks)} tracks; choose one with "
            "4–30 short tracks (pass --playlist-url)")
    works = [{"title": track.get("title") or f"Track {index}",
              "date": "", "genre": "verification", "catalogue": ""}
             for index, track in enumerate(tracks, 1)]
    album = {
        "title": info.get("title") or "Verification Album",
        "channel": info.get("channel", ""),
        "url": playlist_url,
        "playlist_id": info.get("playlist_id", ""),
        "track_count": len(tracks),
        "duration_seconds": int(info.get("duration_seconds") or 0),
        "tracks": tracks,
        "matched_works": [work["title"] for work in works],
    }
    plan = {
        "plan_id": f"live-e2e-{STAMP}-{uuid.uuid4().hex[:6]}",
        "composer": COMPOSER,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {"title": info.get("title", ""), "url": playlist_url},
        "works": works,
        "albums": [album],
        "stats": planner._stats(works, [album]),
        "unmatched_works": [],
        "download_dir": f"downloads/{COMPOSER}",
        "format": "mp3",
        "warnings": [],
    }
    directory = project_dir(project)
    planner.save_plan(directory, plan)
    plan["_project_dir"] = str(directory)
    return plan


def start_via_tool(project: str, plan: Dict[str, Any],
                   safe_download: bool) -> Dict[str, Any]:
    raw = TOOL_REGISTRY.dispatch("start_collection_download", USER, project, {
        "plan_id": plan["plan_id"], "safe_download": safe_download,
        "fmt": "mp3",
    })
    payload = parse_tool_json(raw)
    if not payload.get("ok") or not payload.get("job_id"):
        raise CheckFailure(f"start_collection_download failed: {raw[:800]}")
    state = JOB_MANAGER.get(payload["job_id"])
    if state is None:
        raise CheckFailure(f"job {payload['job_id']} is not in JobManager")
    return payload


# ---------------------------------------------------------------------------
# Phase 1 — live web research
# ---------------------------------------------------------------------------

def phase_web() -> None:
    print("\n=== Phase 1: live web research ===")

    raw = TOOL_REGISTRY.dispatch("wikipedia_search", USER, "live_e2e", {
        "query": "List of compositions by Maurice Ravel", "max_results": 5})
    payload = parse_tool_json(raw)
    titles = [item.get("title", "") for item in payload.get("results", [])]
    REPORT.check("wikipedia_search returns live hits",
                 bool(titles), titles[:4])
    REPORT.check("wikipedia_search finds a Ravel page",
                 any("Ravel" in title for title in titles), titles[:4])

    raw = TOOL_REGISTRY.dispatch("wikipedia_page", USER, "live_e2e", {
        "title": "List of compositions by Maurice Ravel",
        "max_chars": 3000, "start": 0})
    page = parse_tool_json(raw)
    REPORT.check("wikipedia_page returns a paged live article",
                 page.get("ok") and int(page.get("chars") or 0) > 5000,
                 {"chars": page.get("chars"),
                  "next_start": page.get("next_start")})
    REPORT.check("wikipedia_page text is the Ravel catalogue",
                 "Ravel" in (page.get("text") or ""),
                 (page.get("text") or "")[:120])

    raw = TOOL_REGISTRY.dispatch("web_search", USER, "live_e2e", {
        "query": "Maurice Ravel complete works list", "max_results": 5})
    if raw.startswith("Error:") and "Brave" in raw:
        REPORT.note("web", brave="skipped: no Brave key")
        print("SKIP  web_search (no Brave key stored)")
    else:
        search = parse_tool_json(raw)
        urls = [item.get("url", "") for item in search.get("results", [])]
        REPORT.check("web_search returns live Brave results",
                     bool(urls), urls[:3])

    from talos_src.core.agent.tools.research_tools import fetch_page
    fetched = fetch_page("https://en.wikipedia.org/wiki/Maurice_Ravel",
                         max_chars=3000)
    REPORT.check("web_fetch reads a public page",
                 fetched["ok"] and fetched["chars"] > 5000,
                 {"chars": fetched["chars"], "title": fetched["title"]})

    catalogue = wikipedia_catalogue("Maurice Ravel")
    works = [work["title"] for work in catalogue.get("works", [])]
    REPORT.check("live Wikipedia catalogue parses",
                 len(works) >= 100, {"works": len(works),
                                     "warnings": catalogue.get("warnings", [])[:3]})
    REPORT.check("catalogue contains known Ravel works",
                 any("Bol" in title or "Pavane" in title for title in works),
                 [title for title in works if "Bol" in title or "Pavane" in title][:3])

    discovery = search_album_candidates("Maurice Ravel", max_candidates=4,
                                        max_enumerate=2)
    REPORT.check("live YouTube album discovery returns candidates",
                 bool(discovery.get("candidates")),
                 {"candidates": len(discovery.get("candidates", [])),
                  "warnings": discovery.get("warnings", [])[:2]})


# ---------------------------------------------------------------------------
# Phase 2 — negative paths with real transports
# ---------------------------------------------------------------------------

class _RateLimitHandler(BaseHTTPRequestHandler):
    hits = 0

    def do_GET(self):  # noqa: N802 — BaseHTTPRequestHandler API
        type(self).hits += 1
        self.send_response(429)
        self.send_header("Retry-After", "1")
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(b"Too Many Requests")

    def log_message(self, *args):  # keep the test output readable
        pass


def phase_negative() -> None:
    print("\n=== Phase 2: negative paths (real HTTP) ===")
    from talos_src.core.agent.tools.research_tools import fetch_page

    server = ThreadingHTTPServer(("127.0.0.1", 0), _RateLimitHandler)
    port = server.server_address[1]
    local_url = f"http://127.0.0.1:{port}/playlist?list=PLverification"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        # yt-dlp's real HTTP stack receives the 429. This is the rate-limit
        # path the planner/job see when YouTube throttles discovery.
        error = None
        try:
            playlist_info(local_url)
        except Exception as exc:  # expected
            error = exc
        REPORT.check("yt-dlp surfaces a real HTTP 429",
                     error is not None and "429" in str(error),
                     f"{type(error).__name__}: {error}"[:300])
        REPORT.check("the 429 fixture was actually requested",
                     _RateLimitHandler.hits > 0,
                     f"hits={_RateLimitHandler.hits}")

        # The same loopback URL must be refused by web_fetch before any
        # request goes out (SSRF policy), and the refusal must be deliberate.
        before = _RateLimitHandler.hits
        blocked = None
        try:
            fetch_page(local_url)
        except Exception as exc:  # expected
            blocked = exc
        REPORT.check("web_fetch refuses a loopback URL",
                     blocked is not None and "non-public" in str(blocked),
                     str(blocked)[:200])
        REPORT.check("the SSRF refusal happened before the request",
                     _RateLimitHandler.hits == before,
                     f"hits before={before} after={_RateLimitHandler.hits}")
    finally:
        server.shutdown()
        server.server_close()

    # A public 429 exercises fetch_page's own status-code path.
    http_error = None
    try:
        fetch_page("https://httpbin.org/status/429")
    except Exception as exc:  # expected
        http_error = exc
    REPORT.check("web_fetch reports a public HTTP 429",
                 http_error is not None and "429" in str(http_error),
                 str(http_error)[:200])

    scheme_error = None
    try:
        fetch_page("ftp://example.com/file.txt")
    except Exception as exc:  # expected
        scheme_error = exc
    REPORT.check("web_fetch refuses a non-HTTP scheme",
                 scheme_error is not None and "http" in str(scheme_error),
                 str(scheme_error)[:160])

    metadata_error = None
    try:
        fetch_page("http://169.254.169.254/latest/meta-data/")
    except Exception as exc:  # expected
        metadata_error = exc
    REPORT.check("web_fetch refuses the cloud metadata endpoint",
                 metadata_error is not None and "non-public" in str(metadata_error),
                 str(metadata_error)[:160])

    # A real invalid YouTube playlist must fail, not return an empty success.
    invalid_error = None
    started = time.time()
    try:
        playlist_info("https://www.youtube.com/playlist?list="
                      "PL0000000000000000000000000000000000")
    except Exception as exc:  # expected
        invalid_error = exc
    REPORT.check("an invalid YouTube playlist raises",
                 invalid_error is not None,
                 f"{type(invalid_error).__name__}: {invalid_error} "
                 f"({time.time() - started:.1f}s)")


# ---------------------------------------------------------------------------
# Phase 3 — safe-download job through the real tool + JobManager
# ---------------------------------------------------------------------------

def phase_safe(playlist_url: str) -> None:
    print("\n=== Phase 3: safe-download background job ===")
    project = "live_e2e_safe"
    directory = project_dir(project)
    shutil.rmtree(directory / "downloads", ignore_errors=True)
    plan = save_test_plan(project, playlist_url)
    total = len(plan["albums"][0]["tracks"])
    expected = {max(1, round(total * pct / 100)): pct
                for pct in SAFE_PERCENTS}
    expected.pop(total, None)

    payload = start_via_tool(project, plan, safe_download=True)
    job_id = payload["job_id"]
    state = JOB_MANAGER.get(job_id)
    REPORT.check("start_collection_download returns a real job id",
                 bool(job_id), job_id)
    REPORT.check("the worker thread is alive and tracked",
                 any(thread.name == f"talos-job-{job_id}" and thread.is_alive()
                     for thread in threading.enumerate()),
                 f"job thread talos-job-{job_id}")
    REPORT.note("safe_job", job_id=job_id, plan_id=plan["plan_id"],
                tracks=total, expected_checkpoints=expected,
                project=str(directory))

    root = directory / "downloads" / COMPOSER
    observed: Dict[str, Any] = {}
    for count, percent in sorted(expected.items(), key=lambda item: item[1]):
        snapshot = wait_for_state(
            state,
            lambda snap, p=percent: (snap["status"] == "paused"
                                     and (snap.get("checkpoint") or {}).get("percent") == p),
            timeout=600,
            description=f"the {percent}% checkpoint")
        checkpoint = snapshot["checkpoint"]
        REPORT.check(f"checkpoint {percent}% reports its position",
                     checkpoint.get("percent") == percent,
                     checkpoint)
        REPORT.check(f"checkpoint {percent}% detail names {count}/{total}",
                     f"{count}/{total}" in checkpoint.get("detail", ""),
                     checkpoint.get("detail"))
        evidence = file_evidence(root)
        REPORT.check(f"checkpoint {percent}% has {count} finished files",
                     len(evidence) == count,
                     {"files": len(evidence),
                      "bytes": sum(item["bytes"] for item in evidence)})
        REPORT.check(f"checkpoint {percent}% files are non-trivial audio",
                     all(item["bytes"] > 20_000 and item["duration"]
                         for item in evidence),
                     [(item["relative"], item["bytes"], item["duration"])
                      for item in evidence])
        observed[str(percent)] = {
            "files": evidence,
            "bytes": sum(item["bytes"] for item in evidence),
        }
        REPORT.check(f"Continue is accepted at {percent}%",
                     state.request_continue() is True,
                     "request_continue()")

    final = wait_for_state(state, lambda snap: snap["status"] in TERMINAL,
                           timeout=600, description="job completion")
    REPORT.check("safe-download job completes",
                 final["status"] == "completed", final["status"])
    REPORT.check("safe-download reaches 100%",
                 final["progress"] == 100.0, final["progress"])
    REPORT.check("result reports every track downloaded",
                 final["result"]["downloaded"] == total
                 and final["result"]["failed"] == 0,
                 final["result"])

    evidence = file_evidence(root)
    REPORT.check("all tracks exist on disk",
                 len(evidence) == total, len(evidence))
    REPORT.check("all files have unique content hashes",
                 len({item["sha256"] for item in evidence}) == total,
                 len({item["sha256"] for item in evidence}))
    durations = [item["duration"] for item in evidence
                 if item["duration"] is not None]
    expected_seconds = plan["albums"][0]["duration_seconds"]
    REPORT.check("ffprobe confirms real audio durations",
                 len(durations) == total
                 and abs(sum(durations) - expected_seconds) <= max(30, expected_seconds * 0.05),
                 {"probed": len(durations),
                  "sum_seconds": round(sum(durations), 1),
                  "expected": expected_seconds})
    REPORT.check("no .part or unconverted .webm files remain",
                 not list(root.rglob("*.part"))
                 and not list(root.rglob("*.webm")),
                 [str(path) for path in root.rglob("*.part")][:5])
    REPORT.check("the job thread has exited",
                 not any(thread.name == f"talos-job-{job_id}" and thread.is_alive()
                         for thread in threading.enumerate()),
                 job_id)
    REPORT.note("safe_result", job_id=job_id, status=final["status"],
                result=final["result"],
                total_bytes=sum(item["bytes"] for item in evidence),
                files=[item["relative"] for item in evidence],
                checkpoints=observed,
                logs=final["logs"][-10:])


# ---------------------------------------------------------------------------
# Phase 4 — abort at a checkpoint through the real control handler
# ---------------------------------------------------------------------------

def phase_abort(playlist_url: str) -> None:
    print("\n=== Phase 4: abort at the 25% checkpoint ===")
    project = "live_e2e_abort"
    directory = project_dir(project)
    shutil.rmtree(directory / "downloads", ignore_errors=True)
    plan = save_test_plan(project, playlist_url)
    total = len(plan["albums"][0]["tracks"])
    first_checkpoint = max(1, round(total * 25 / 100))

    payload = start_via_tool(project, plan, safe_download=True)
    job_id = payload["job_id"]
    state = JOB_MANAGER.get(job_id)
    root = directory / "downloads" / COMPOSER

    wait_for_state(state,
                   lambda snap: snap["status"] == "paused"
                   and (snap.get("checkpoint") or {}).get("percent") == 25,
                   timeout=600, description="the 25% checkpoint")
    at_pause = file_evidence(root)
    REPORT.check("abort test reached 25% with files written",
                 len(at_pause) == first_checkpoint,
                 {"files": len(at_pause), "expected": first_checkpoint})

    response = ingest_router.api_job_control(job_id, {"action": "stop"})
    REPORT.check("the job-control handler accepts stop",
                 response.get("ok") is True and response.get("changed") is True,
                 {"ok": response.get("ok"), "changed": response.get("changed")})

    final = wait_for_state(state, lambda snap: snap["status"] in TERMINAL,
                           timeout=120, description="cancel completion")
    REPORT.check("the stopped job is cancelled",
                 final["status"] == "cancelled", final["status"])
    REPORT.check("the job stops before the next track",
                 final["result"]["downloaded"] == first_checkpoint,
                 final["result"])

    before = [(item["relative"], item["sha256"], item["bytes"])
              for item in at_pause]
    time.sleep(3)
    after = [(item["relative"], item["sha256"], item["bytes"])
             for item in file_evidence(root)]
    REPORT.check("no files appeared after the abort",
                 before == after,
                 {"before": len(before), "after": len(after)})
    REPORT.check("the aborted worker thread has exited",
                 not any(thread.name == f"talos-job-{job_id}" and thread.is_alive()
                         for thread in threading.enumerate()),
                 job_id)
    REPORT.note("abort_result", job_id=job_id, status=final["status"],
                result=final["result"], files=[item["relative"] for item in at_pause],
                logs=final["logs"][-10:])


# ---------------------------------------------------------------------------
# Phase 5 — missing ffmpeg fails deliberately
# ---------------------------------------------------------------------------

def phase_missing_ffmpeg(playlist_url: str) -> None:
    print("\n=== Phase 5: missing ffmpeg dependency ===")
    project = "live_e2e_nodeps"
    directory = project_dir(project)
    shutil.rmtree(directory / "downloads", ignore_errors=True)
    plan = save_test_plan(project, playlist_url)
    total = len(plan["albums"][0]["tracks"])

    node = find_node_runtime()
    if not node:
        raise CheckFailure("no Node runtime found for the ffmpeg test")
    bindir = Path(tempfile.mkdtemp(prefix="talos-noffmpeg-bin-"))
    os.symlink(node, bindir / "node")
    old_path = os.environ.get("PATH", "")
    os.environ["PATH"] = str(bindir)
    try:
        payload = start_via_tool(project, plan, safe_download=False)
        job_id = payload["job_id"]
        state = JOB_MANAGER.get(job_id)
        final = wait_for_state(state, lambda snap: snap["status"] in TERMINAL,
                               timeout=600, description="ffmpeg-failure job")
    finally:
        os.environ["PATH"] = old_path

    root = directory / "downloads" / COMPOSER
    REPORT.check("missing ffmpeg fails the job (not completed)",
                 final["status"] == "failed", final["status"])
    REPORT.check("missing ffmpeg leaves no files behind",
                 not media_files(root)
                 and not list(root.rglob("*.webm"))
                 and not list(root.rglob("*.part")),
                 [str(path) for path in root.rglob("*") if path.is_file()][:5])
    REPORT.check("the failure names the missing dependency",
                 any("ffmpeg/ffprobe are required" in line
                     for line in final["logs"]),
                 final["logs"][-5:])
    REPORT.check("no track is counted as downloaded",
                 final["result"]["downloaded"] == 0
                 and final["result"]["failed"] == total,
                 final["result"])
    REPORT.note("nodeps_result", job_id=job_id, status=final["status"],
                result=final["result"], node=node, logs=final["logs"][-8:])


# ---------------------------------------------------------------------------
# Phase 6 — the real HTTP agent endpoint (optional)
# ---------------------------------------------------------------------------

def _http_auth_headers(user: str) -> Dict[str, str]:
    try:
        from src.auth_keys import create_session_token
        return {"Authorization": f"Bearer {create_session_token(user)}"}
    except Exception:  # noqa: BLE001
        return {}


def phase_agent_http(server: str, playlist_url: str) -> None:
    print("\n=== Phase 6: HTTP /api/agent → job control ===")
    project = "live_e2e_agent"
    directory = project_dir(project)
    shutil.rmtree(directory / "downloads", ignore_errors=True)
    plan = save_test_plan(project, playlist_url)
    total = len(plan["albums"][0]["tracks"])
    message = (
        f"The collection plan is already prepared and APPROVED: plan_id="
        f"{plan['plan_id']}. Call start_collection_download now with "
        f"plan_id={plan['plan_id']}, safe_download=true, fmt='mp3'. Do not "
        "call prepare_composer_collection again. Then tell me the job id.")
    auth_headers = _http_auth_headers(USER)
    response = requests.post(server.rstrip("/") + "/api/agent", json={
        "message": message, "user_id": USER, "project_id": project,
        "history": [],
    }, headers=auth_headers, timeout=240)
    response.raise_for_status()
    payload = response.json()
    REPORT.check("the HTTP agent request succeeded",
                 payload.get("ok") is True, payload.get("error", ""))
    calls = payload.get("tool_calls") or []
    job_ids = [str(call.get("job_id")) for call in calls
               if call.get("job_id")]
    REPORT.check("the agent called start_collection_download",
                 any(call.get("tool") == "start_collection_download"
                     for call in calls),
                 calls)
    REPORT.check("the HTTP agent returned a job id", bool(job_ids), job_ids)
    job_id = job_ids[0]

    root = directory / "downloads" / COMPOSER
    seen_percents: List[int] = []
    deadline = time.time() + 900
    while time.time() < deadline:
        snap = requests.get(f"{server.rstrip('/')}/api/jobs/{job_id}",
                            headers=auth_headers, timeout=30).json()["job"]
        if snap["status"] == "paused":
            percent = (snap.get("checkpoint") or {}).get("percent")
            if percent in SAFE_PERCENTS and percent not in seen_percents:
                seen_percents.append(percent)
                files = media_files(root)
                REPORT.check(f"HTTP pause at {percent}% shows files on disk",
                             len(files) > 0,
                             {"files": len(files)})
                control = requests.post(
                    f"{server.rstrip('/')}/api/jobs/{job_id}/control",
                    json={"action": "continue"}, headers=auth_headers,
                    timeout=30).json()
                REPORT.check(f"HTTP Continue is accepted at {percent}%",
                             control.get("ok") is True
                             and control.get("changed") is True, control)
        elif snap["status"] in TERMINAL:
            break
        time.sleep(0.5)
    else:
        raise CheckFailure("HTTP agent job did not finish in 900s")

    REPORT.check("the HTTP agent job completed",
                 snap["status"] == "completed", snap["status"])
    REPORT.check("the HTTP job paused at all three checkpoints",
                 seen_percents == list(SAFE_PERCENTS), seen_percents)
    evidence = file_evidence(root)
    REPORT.check("the HTTP agent job wrote every track",
                 len(evidence) == total, {"files": len(evidence),
                                          "expected": total})
    REPORT.note("agent_http_result", job_id=job_id, status=snap["status"],
                reply=(payload.get("reply") or "")[:500],
                tool_calls=calls, checkpoints=seen_percents,
                files=[item["relative"] for item in evidence])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    global USER
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", default=USER,
                        help="User whose vault keys are exercised (default Panos)")
    parser.add_argument("--playlist-url", default=DEFAULT_PLAYLIST,
                        help="A real playlist with 4–30 short, public tracks")
    parser.add_argument("--server", default="http://127.0.0.1:7860",
                        help="Running Talos server for --agent-http")
    parser.add_argument("--agent-http", action="store_true",
                        help="Also drive the real /api/agent endpoint")
    parser.add_argument("--only", choices=("web", "negative", "safe",
                                          "abort", "nodeps", "agent"),
                        help="Run one phase only")
    args = parser.parse_args()
    USER = args.user

    environment = {
        "python": sys.version.split()[0],
        "yt_dlp": None,
        "ffmpeg": shutil.which("ffmpeg"),
        "node": find_node_runtime(),
        "node_version": None,
        "disk_free_gb": round(shutil.disk_usage(PROJECT_ROOT).free / 1e9, 2),
    }
    try:
        import yt_dlp
        environment["yt_dlp"] = yt_dlp.version.__version__
    except Exception:
        pass
    if environment["node"]:
        try:
            environment["node_version"] = subprocess.run(
                [environment["node"], "--version"], capture_output=True,
                text=True, timeout=10).stdout.strip()
        except Exception:
            pass
    REPORT.note("environment", **environment)

    phases = {
        "web": lambda: phase_web(),
        "negative": lambda: phase_negative(),
        "safe": lambda: phase_safe(args.playlist_url),
        "abort": lambda: phase_abort(args.playlist_url),
        "nodeps": lambda: phase_missing_ffmpeg(args.playlist_url),
        "agent": lambda: phase_agent_http(args.server, args.playlist_url),
    }
    selected = [args.only] if args.only else list(phases)
    if args.agent_http and "agent" not in selected:
        selected.append("agent")

    failed = False
    for name in selected:
        try:
            phases[name]()
        except Exception as exc:  # one failed phase must not hide the rest
            failed = True
            REPORT.fail(f"phase {name} completed",
                        f"{type(exc).__name__}: {exc}")
    failed = failed or not all(item["ok"] for item in REPORT.checks)
    REPORT.write()
    print(f"\n{'PASS' if not failed else 'FAIL'}: "
          f"{len(REPORT.checks)} checks, "
          f"{sum(1 for item in REPORT.checks if not item['ok'])} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
