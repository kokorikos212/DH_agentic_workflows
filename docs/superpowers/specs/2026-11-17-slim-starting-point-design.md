# Slim starting point after the benchmark — design

**Date:** 2026-11-17
**Branch:** `feat/turn-exhaustive-dialogue`
**Status:** awaiting approval before implementation

## Intent

The repository was copied from `~/Desktop/py/portfolio/DH_agentic_workflows` to
`/mnt/myssd/ISL-CTU/DH_agentic_workflows` after a benchmark run. The benchmark
outputs (`output_phase1/`, `artifacts/`) were deliberately left behind, but the
copy also lost `engines/` and carries a venv whose scripts still point at the
old path. The goal is a working, minimal base from which development continues.

## Goals

- The app boots from the new path and serves the SPA.
- The pytest suite collects and runs; results are compared against the old
  checkout's baseline so pre-existing failures are not mistaken for regressions.
- The venv reports the new prefix and its pip/console scripts operate on it.
- Only files with no importer, no runtime role, or no ongoing development role
  are removed.

## Non-goals

- No feature removal. Option C (retiring the deliberation engine or other
  subsystems) was declined.
- No deletion of runtime/user data: `data/users/`, `db/`, `dist/`,
  `frontend/node_modules/`, `tests/fixtures/`.
- No venv recreation unless repointing proves insufficient.
- No git history rewrite and no push.

## Approaches considered

- **A — repair only:** fix the venv and restore `engines/`, keep everything else.
- **B — repair + prune (chosen):** A plus removal of proven-dead files, stale
  config/doc references, and a single cleanup commit.
- **C — feature retirement:** B plus deleting subsystems no longer developed.
  Declined; the deliberation engine, discourse graph, ingestion, parliament and
  collections all remain.

## Decisions

### Venv

Rewrite the 77 hardcoded references from
`/home/thinpan/Desktop/py/portfolio/DH_agentic_workflows/venv` to
`/mnt/myssd/ISL-CTU/DH_agentic_workflows/venv`: `venv/bin/activate*`, every
console-script shebang in `venv/bin/`, and
`venv/share/jupyter/kernels/talos-backend/kernel.json`. The Python binary and
`pyvenv.cfg` already resolve correctly. Recreate only if verification finds
residual breakage.

### Engines

Restore `engines/` from `HEAD`. Re-delete only
`engines/Digital_Humanities/assets/precomputed/bench_1_1_rebuttal/` and
`bench_1_2_escalation/` — benchmark outputs with no importer. All other
precomputed cases stay; the app's catalogue reads them.

### Prune

Delete:

- `dd` — 52 KB terminal escape dump of a commit.
- `scripts/legacy/` — retired entry points; its own README records zero
  importers.
- `.nbexec/`, `.pytest_cache/`, every `__pycache__/` — generated caches.
- `COMPACT_SUMMARY.md` — git-ignored session notes.
- `.superpowers/` — 18 MB of prior task briefs, self-ignored; recoverable from
  the old checkout.
- `.dockerignore` — no Dockerfile exists and its paths describe an older layout.
- `src/core/discourse_graph/EXPERIMENTS/` — tracked notebook/scraper with no
  importer.
- `src/audio.py` — re-export shim with no importer.

Keep: `00.control_pannel/` (dev notebooks), `graphify-out/` (generated but
tracked and used by the graphify workflow), `docs/978-3-319-69459-7_16.pdf`,
runtime data, `dist/`, `frontend/node_modules/`, `tests/fixtures/`.

### Deletions already present in the working tree

Keep deleted (they are intentional): `assets/` (duplicate of `lib/`),
`app_uses/` (moved to `00.control_pannel/`), and the two `bench_*` folders
above. `data/moke.json` is **restored**: `MockEngine`, `scripts/cli.py --mock`
and the agent tools' `use_mock` path read it (see
`tests/test_mock_data.py`).

### Doc/config updates

- `.gitignore`: keep the `!data/moke.json` negation and its two-file comment.
- `docs/README.md`: remove the `src/audio.py` and `scripts/legacy` entries.
- `docs/EXPLAINABILITY_GRAPH.md`: remove the retired-entry-points link.
- `requirements-notebook.txt`: fix the moved schema path.
- `docs/VENDORED.md`: add a short relocation note; leave provenance history
  intact.

### Commit strategy

One commit on the current branch for the repair and prune (including the
deletions already in the working tree). The 7 modified experiment files stay
uncommitted unless asked otherwise.

## Verification (real execution, no mocks)

1. `venv/bin/python -c 'import sys; print(sys.prefix, sys.executable)'` reports
   the new path; `venv/bin/pip --version` reports the new path; a grep for the
   old path across `venv/` returns zero files.
2. `venv/bin/python -c 'import core.audio, src.config, fastapi, torch'` succeeds.
3. `venv/bin/python -m pytest tests -q` in the new tree; the same command is run
   in the old checkout first to establish the baseline. Any failure is reported
   as-is.
4. `venv/bin/python scripts/verify_backend_imports.py`.
5. Boot `venv/bin/python app.py`, curl `/api/health` and `/`, then stop the
   server.
6. `git status` and `git diff --stat` show the final state.

## Risks

- The full suite may contain failures unrelated to this cleanup; the old-checkout
  baseline is what distinguishes them.
- A console script outside the 77 grep hits could retain the old path; the
  post-fix grep and `pip --version` catch this.
- Removing `.superpowers/`, `scripts/legacy/` and the cache directories loses
  local-only material; the old checkout and git history retain it.
