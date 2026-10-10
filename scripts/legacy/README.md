# `scripts/legacy/` — retired entry points

Nothing in this folder is imported by the application, the tests, or any other
script. It is kept because deleting working-looking code without explanation is
how a repository loses the record of what it used to do — but nothing here
should be run, extended, or treated as a reference for current behaviour.

Everything below was verified by searching the whole repository for importers
and textual references: **zero** for all six.

## Stale copies of the engines

These are byte-identical duplicates of files that live in the engine
checkouts. They were copied here at some point and then stopped tracking their
originals. Each one's canonical home is named; **changes belong there, not
here**, and if you need the capability use the engines themselves — or, for
what the platform actually runs, `engines/` (see `docs/VENDORED.md`).

| File | Identical to | What it is |
| --- | --- | --- |
| `engine.py` | `yt-media-pipeline/core/engine.py` | Harvest engine |
| `proxy_engine.py` | `yt-media-pipeline/core/proxy_engine.py` | Proxy rotation |
| `utils.py` | `yt-media-pipeline/core/utils.py` | Shared helpers |
| `Talos_RDF_Viewer.py` | `Digital_Humanities/…` Flask viewer | The pre-studio RDF viewer |
| `run_pipeline.py` | `Digital_Humanities/run_pipeline.py` | DH's own CLI entry point |

`run_pipeline.py` also could not have worked from here: it puts its own
directory on `sys.path` and then does `from src.cli import main`, which
resolves to Digital_Humanities' `src` package, not this repository's. The
studio's real entry points are `app.py` (the FastAPI server) and
`scripts/e2e_pipeline.py` (the end-to-end check).

## `validate_pipeline.py` — bit-rotted, not merely superseded

This one is *this* repository's file, and it is broken rather than redundant.
It calls four private helpers on the old Flask `app.py` that no longer exist in
the FastAPI application:

| Called | Status |
| --- | --- |
| `app._normalize_yt_input` | now `core.ingestion.service.normalize_yt_input` |
| `app._ingest_stream` | now `core.ingestion.service.ingest_stream` |
| `app._register_yt_download` | now `core.ingestion.persistence.register_yt_download` |
| `app._transcribe_local_audio` | now `core.ingestion.service.transcribe_local_audio` |
| `app._synthesize_graph` | now `core.discourse_graph.build_discourse_graph` |

It runs from top to bottom and dies on the first call. Its coverage was
replaced, properly, by the test suite:

- `tests/test_backend_smoke.py` — the HTTP surface end to end
- `tests/test_document_staging.py` — staging, persistence, sandbox reads
- `tests/test_jobs.py` — the job lifecycle `validate_pipeline.py` approximated
  with print statements

Run `venv/bin/pytest tests/ -v` instead. That is the pipeline validation now.
