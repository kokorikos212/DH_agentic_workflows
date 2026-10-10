# Vendored engines

`engines/` holds a copy of the two engines this platform runs — the *runtime
closure only*, not the whole repositories. This file is the sync contract: what
was copied, from where, what was changed, and what to do when re-syncing.

The engines' own checkouts (`../Digital_Humanities`, `../yt-media-pipeline`)
are untouched and remain their canonical homes. They are **never** written to
from here — not committed, not pushed, not patched. Everything below is a copy
that lives entirely inside this repository.

## What is vendored

| Vendored at | Copied from | Upstream ref | Size |
|---|---|---|---|
| `engines/Digital_Humanities/` | `Digital_Humanities/src`, `Digital_Humanities/assets/precomputed` | `main` @ `bca8568` | 952K, 62 files |
| `engines/yt-media-pipeline/` | `yt-media-pipeline/{core,agent,config,analytics,exporters}`, `skills.md`, `data/{channel_ids,moke}.json` | `unified-platform` @ `85f7582` | 648K, 31 files |

**Both copies include uncommitted working-tree state**, because that is what was
running at vendoring time (2026-10-10):

- Digital_Humanities — modified `src/auth.py`, `src/auth_keys.py`; untracked
  `assets/precomputed/truncated_debate/`.
- yt-media-pipeline — modified `core/utils.py`; the untracked `core/audio/`
  package, which replaced the deleted `core/audio.py` (the deletion itself is
  not carried over — the package is what this platform imports).

So a re-sync must diff against the **working tree**, not against the recorded
commit, or it will silently revert those edits.

### Deliberately not copied

| Path | Why |
|---|---|
| `Digital_Humanities/lib/` | This repository's `lib/` is already byte-identical (`diff -rq` clean); `app.py` serves that one at `/lib/*`. |
| `Digital_Humanities/src/schemas.py`, `src/cli/{metrics,batch_transcribe}.py` | Verified to have no importer in this platform. |
| `yt-media-pipeline/core/proxy_engine.py` | Same — no importer. |
| Both engines' `run_pipeline.py`, `app.py`, `cli.py`, frontends, `tests/` | Their own application entry points. This platform has its own (`app.py`, `scripts/`). |
| `Digital_Humanities/assets/` minus `precomputed/` | Posters, screenshots, logs — not read at runtime. `precomputed/` **is** copied: the vendored `src/precomputed.py` is dead without it. |

## The two patches

Every local edit is marked `# [VENDORED PATCH]` in the file. There are exactly
two, and they are the only files in `engines/` that differ from upstream:

### 1. `engines/Digital_Humanities/src/config.py` — `TALOS_PROJECT_ROOT`

`Config.project_root` reads `os.environ.get("TALOS_PROJECT_ROOT")` before
falling back to `Path(__file__).resolve().parent.parent`. With the variable
unset, behaviour is byte-for-byte what upstream does.

This is the single lever that moves `data/users/`, `output/`, `.env` and
everything else derived from `project_root` — including `resolve_project_dir()`
and `graphs_dir` — under this repository instead of the engine checkout.

### 2. `engines/yt-media-pipeline/config/settings.py` — anchoring relative paths

A `model_validator(mode="after")` re-anchors every relative `Path` field to
`TALOS_PROJECT_ROOT` when it is set, and does nothing when it is not.

Anchoring in `settings.py` rather than in the callers is deliberate: consumers
resolve these through `_resolve_settings_path()` (`agent/tools.py`) and
`_resolve_path()` (`agent/channel_playlists.py`), which return absolute paths
untouched — but some pass `settings.output_dir` straight to the downloader.
Anchoring at the source fixes both paths at once, and fixes a live bug: today
`channel_ids_json` is a raw relative path, so `harvest` reports "No channel IDs
configured" whenever the process cwd is not the engine root.

Values supplied through the environment or `.env` still win; an absolute value
is never rewritten.

**Neither patch is needed (or has any effect) when the engines run standalone**
— `TALOS_PROJECT_ROOT` is set only by this repository.

## Who sets `TALOS_PROJECT_ROOT`

`bind_engine_paths()` in `src/paths.py` is the one definition. It sets the
variable with `setdefault` (so an explicit environment value wins) and prepends
the two engine roots to `sys.path[0]`. It is called by `app.py`; entry points
that never import `app` mirror it, because importing `src.paths` would claim
the bare name `src` before the engine is bound:

- `tests/conftest.py`
- `scripts/cli.py`, `scripts/harness_cli.py`
- `scripts/e2e_pipeline.py`, `scripts/verify_backend_imports.py`

Ordering is load-bearing and unchanged from before the vendoring: both engine
roots are *prepended* (so `from src.*` / `from core.*` resolve to the engines)
and this repository's root is *appended* (so `import app` works for the test
suite without shadowing an engine module).

## What moved here as data

`TALOS_PROJECT_ROOT` points the engines at this repository, so the data they
read and write now lives here. Paths moved in (see `.gitignore` — none of it is
committed):

| Path | Was | Holds |
|---|---|---|
| `data/users/` | `Digital_Humanities/data/users/` | Per-user project sandboxes |
| `output/` | `Digital_Humanities/output/` | Graphs, RDF, verse, conversations |
| `.env` | `Digital_Humanities/.env` | API keys |
| `db/` | `yt-media-pipeline/db/` | `political.db`, `player.db` |
| `downloads/` | `yt-media-pipeline/downloads/` | Downloaded media, manifests |
| `data/{channel_ids,moke}.json` | `yt-media-pipeline/data/` | Channel roster, offline mock set |

The two roster files are the exception to the data ignore rules: they are small,
needed at runtime, and committed — see the negations in `.gitignore`.

## Re-syncing

There is no automated sync, deliberately: the closure is small and the two
patches are the whole divergence. To refresh from upstream:

```bash
cd /home/thinpan/Desktop/py/portfolio/agentic_workflows
rsync -a --exclude=__pycache__ --exclude=*.pyc \
  Digital_Humanities/src/ \
  DH_agentic_workflows/engines/Digital_Humanities/src/
rsync -a --exclude=__pycache__ --exclude=*.pyc \
  yt-media-pipeline/core/ yt-media-pipeline/agent/ yt-media-pipeline/config/ \
  yt-media-pipeline/analytics/ yt-media-pipeline/exporters/ \
  DH_agentic_workflows/engines/yt-media-pipeline/
# then: re-apply the two [VENDORED PATCH] blocks, which rsync just overwrote,
# and re-check the excluded-files table above still holds.
```

Then run `./venv/bin/python -m pytest tests/ -q` (expect 408 passed, 13 skipped)
and `./venv/bin/python scripts/verify_backend_imports.py`.

## Verification

- `./venv/bin/python -m pytest tests/ -q` — **408 passed, 13 skipped**
- `./venv/bin/python scripts/verify_backend_imports.py` — all checks pass
- `./venv/bin/python scripts/harness_cli.py --manifest` — the tool catalogue
  loads from the vendored `agent/`
- `git status` in **both** engine checkouts shows no new files after a full
  session — the proof that nothing writes into them any more

## Known, unfixed

Generated graphs have two possible homes and not every reader agrees on which:

- `engines/Digital_Humanities/src/tools/triples.py:97` writes
  `ontology_<timestamp>.ttl` into `config.rdf_dir` — the **global**
  `output/rdf/` (read back by `src/cli/pipeline.py:209`, which agrees with it).
- `src/core/discourse_graph/builder.py:169`, in this repository, adopts the
  newest `*.ttl` from the **per-project sandbox**
  (`newest_sandbox_file(user_id, project_id, "*.ttl")`).

So a graph produced by the engine's pipeline tool and a graph the studio picks
up can be different files. This mismatch predates the vendoring; both paths
simply resolve under this repository now rather than under the engine. It is
recorded here so it is not mistaken for collateral damage from the move.
