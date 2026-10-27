# Composer Collection Tools — Design

**Date:** 2026-10-23
**Status:** Approved for implementation by direct request (agent is building while the operator creates a Brave API key).

## Intent

Let the Studio agent turn a composer name into a downloaded, album-organised
music collection:

1. Browse the web for an authoritative work catalogue (Wikipedia and other
   sources).
2. Search YouTube for album-length playlists that cover those works.
3. Present a pre-download report: works found, works covered, albums, tracks,
   total duration, estimated disk size, unmatched works.
4. On the operator's approval, download the albums into
   `<project>/downloads/<Composer>/<Album>/` while the telemetry dock streams
   progress.
5. Support an immediate stop at any point, and an optional "safe download"
   mode that pauses at 25%, 50% and 75% for a continue/stop decision.

The flow is a general capability. Ravel is the acceptance case.

## Goals

- General web research: keyed Brave search (third vault entry), page fetch with
  readable-text extraction, keyless Wikipedia search/page tools.
- Analytical YouTube search: playlist and video search without a YouTube API
  key (yt-dlp), with scoring against the catalogue.
- A persisted collection plan so approval and download are separate requests.
- A managed background job with pause / continue / stop and live logs.
- Optional safe-download checkpoints every 25%.
- Brave key stored per user in the existing enclave, masked in the UI.

## Non-goals

- No YouTube Data API dependency for search (keyless yt-dlp instead).
- No music-server integration, tagging, or library management.
- No automatic purchase/licensing decisions; the operator approves downloads.
- No change to the existing channel/ingest flows.

## Components

### 1. Key vault

`src/routers/auth.py::_KEY_NAME_MAP` gains `"brave": "BRAVE_API_KEY"`.
The SPA Key Enclave gains a Brave Search API Key field, saved with the other
keys. `resolve_api_key(user_id, "BRAVE_API_KEY")` already resolves user key →
environment.

### 2. Research tools (`src/core/agent/tools/research_tools.py`)

- `web_search(query, max_results=5)` — Brave Web Search API; compact results
  (title, URL, snippet). Actionable error when no key is stored.
- `web_fetch(url, max_chars=6000, start=0)` — HTTP(S) fetch, redirect-aware
  SSRF guard (loopback/private/link-local/metadata addresses blocked), HTML →
  readable text via BeautifulSoup, bounded output with an offset for paging.
- `wikipedia_search(query, max_results=5)` — MediaWiki search API (keyless).
- `wikipedia_page(title, max_chars=6000, start=0)` — full rendered page text
  (keyless), section headings preserved.

All results are compact JSON strings; the agent router caps tool output at
4 000 characters, so tools page rather than dump.

### 3. YouTube search tools (`src/core/agent/tools/youtube_search_tools.py`)

- `youtube_search(query, kind="playlist", max_results=10)` — yt-dlp flat
  extraction. Playlists use the `sp=EgIQAw%3D%3D` results filter; videos use
  `ytsearchN:`. Returns title, URL, channel, duration where known.
- `youtube_playlist_info(url)` — flat enumeration: title, entry count, total
  duration, per-track titles/durations (bounded).

### 4. Collection planner (`src/core/collections/`)

- `catalogue.py` — resolve a composer's Wikipedia "List of compositions by …"
  page, parse work tables (M./Title/Scoring/Date/Notes and the common
  Title/Date variants) under section headings, normalise titles. Falls back to
  list items when no table matches. Returns works with title/date/genre.
- `youtube.py` — keyless search + playlist enumeration via yt-dlp.
- `planner.py` — score albums against the catalogue (composer match, album
  keywords, work-title coverage, duration), greedy set-cover selection,
  coverage stats, size estimate, plan persistence under
  `<project>/collections/<composer-slug>/plan.json`.
- `downloader.py` — background-job runner: enumerate each album, download
  tracks one at a time through the vendored `AudioDownloader`, write
  `<project>/downloads/<Composer>/<Album>/NN. Title.mp3`, emit telemetry,
  honour stop/continue and optional 25% checkpoints.

Tool wrappers (`src/core/agent/tools/collection_tools.py`):

- `prepare_composer_collection(composer, max_albums=12)` → plan id + report.
- `start_collection_download(plan_id, safe_download=False, fmt="mp3")` →
  `{"ok": true, "job_id": …}` immediately; the job runs in the background.

### 5. Jobs

`JobState` gains `checkpoint`, `request_stop()`, `request_continue()`,
`should_stop()` and `wait_at_checkpoint(percent, detail)`. New statuses:
`paused` and `cancelled` (the latter joins `TERMINAL`). The 100%-progress
invariant is preserved for every terminal state.

`POST /api/jobs/{job_id}/control` with `{"action": "stop" | "continue"}`.
The agent router copies a tool result's `job_id` onto the tool-call entry so
the SPA can follow the job it just started.

### 6. UI

- Key Enclave: Brave key input.
- Agent panel: a collection-download card with progress, stage/detail, the last
  log line, a Continue button while paused at a checkpoint, and a Stop button
  while the job is active.
- Telemetry dock: job log lines are appended to the existing log stream.
- `api.jobControl()` and extended `JobSnapshot` types.

## Security

- Brave key never leaves the server except masked.
- `web_fetch` validates scheme and every redirect hop; blocks loopback,
  private, link-local and cloud-metadata addresses.
- Fetch body capped (2 MB), text output capped.
- Composer/album names are sanitised before touching the filesystem.
- Plans are stored inside the caller's project sandbox; downloads too.

## Failure behaviour

- Missing Brave key → search tool returns a clear "save a Brave key in the
  Key Enclave" error; Wikipedia tools still work.
- Catalogue extraction failure → report what was found, do not invent works.
- A dead track/album is logged and skipped; the run continues.
- Stop → current state ends `cancelled`, files already written stay.
- Safe-download pause → state `paused`; the worker waits until continue/stop.

## Tests

Offline unit tests for: Brave key mapping/resolution, SSRF guard, HTML text
extraction, Wikipedia table parsing (recorded HTML fixture), album scoring and
coverage, plan persistence, job pause/continue/stop mechanics, and the
collection download loop with a fake downloader.
