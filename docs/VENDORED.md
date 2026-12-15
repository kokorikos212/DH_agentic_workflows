# Vendored engines

`engines/` holds a copy of the two engines this platform runs — the *runtime
closure only*, not the whole repositories. This file is the sync contract: what
was copied, from where, what was changed, and what to do when re-syncing.

The engines' own checkouts (`../agentic_workflows/Digital_Humanities`,
`../agentic_workflows/yt-media-pipeline`) are untouched and remain their
canonical homes. They are **never** written to from here — not committed, not
pushed, not patched. Everything below is a copy that lives entirely inside this
repository.

## Where this repository sits

```
~/Desktop/py/portfolio/
├── DH_agentic_workflows/        this repository (the studio)
└── agentic_workflows/
    ├── Digital_Humanities/      engine checkout — canonical, never written to
    └── yt-media-pipeline/       engine checkout — canonical, never written to
```

It sits **beside** the engines, not above them. On 2026-10-10 it was moved here
from `portfolio/agentic_workflows/DH_agentic_workflows`, where it had been the
only entry in a directory whose name it merely repeated. The binding did not
change — `src/paths.py` resolves the engines relative to this repository — only
the relative hops: `../agentic_workflows/<engine>` instead of `../<engine>`.

Because the move was `mv` within one filesystem it was instant and carried the
tree whole: working tree, `.git`, all commits, branch `restructure/self-contained`.
Three things needed repointing afterwards:

- **The engine symlinks** (table below) were rewritten with `os.path.relpath`,
  so they still resolve to this repository's data.
- **The Claude Code project directory.** Session history is keyed by a slug of
  the working directory, so `~/.claude/projects/-home-thinpan-Desktop-py-portfolio-DH-agentic-workflows`
  is a symlink to the pre-move directory, which the running session kept
  writing to during the move.
- **A shim at the old path.** `portfolio/agentic_workflows/DH_agentic_workflows`
  is a symlink to this repository, so shells holding a stale cwd keep working —
  including the `talos()` launcher in `~/.bashrc`, which still `cd`s to the old
  path. It can be deleted once every terminal has been restarted; the launcher
  lives outside this repository and was deliberately not edited.

> **Relocated 2026-11-17.** This checkout now lives at
> `/mnt/myssd/ISL-CTU/DH_agentic_workflows`; the layout above records where it
> sat when the engines were vendored. The vendored copies under `engines/`
> moved with it. The canonical engine checkouts named above are not present on
> this machine, so a future re-sync needs them restored first.

## What is vendored

| Vendored at | Copied from | Upstream ref | Size |
|---|---|---|---|
| `engines/Digital_Humanities/` | `Digital_Humanities/src`, `Digital_Humanities/assets/precomputed` | `main` @ `bca8568` | 684K, 62 files |
| `engines/yt-media-pipeline/` | `yt-media-pipeline/{core,agent,config,analytics,exporters}`, `skills.md` | `unified-platform` @ `85f7582` | 348K, 29 files |

The channel roster (`data/{channel_ids,moke}.json`) is **not** vendored under
`engines/`: it is runtime configuration, not code, so it lives with the other
runtime data at `data/` (below).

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

## The six patches

Every local edit is marked `# [VENDORED PATCH]` in the file — seventeen
markers across nine files, and those nine are the only files in `engines/`
that differ from upstream:

### 1. `engines/Digital_Humanities/src/config.py` — project root and VLM selection

**a. `TALOS_PROJECT_ROOT`.** `Config.project_root` reads
`os.environ.get("TALOS_PROJECT_ROOT")` before falling back to
`Path(__file__).resolve().parent.parent`. With the variable unset, behaviour is
byte-for-byte what upstream does.

This is the single lever that moves `data/users/`, `output/`, `.env` and
everything else derived from `project_root` — including `resolve_project_dir()`
and `graphs_dir` — under this repository instead of the engine checkout.

**b. `vlm_fallback_models`, and the two model fields read from `.env`.**
`vlm_fallback_models` is a new list field (comma-separated
`VLM_FALLBACK_MODELS`, defaulting to Qwen2.5-VL 7B then 3B), and `load_env`
gained clauses for `BYTEZ_VL_MODEL` and `VLM_FALLBACK_MODELS`.

The `load_env` clauses fix a live bug rather than adding a feature: both fields
have an `os.environ` `default_factory`, but that factory runs at **import**
time and this project parses `.env` by hand instead of exporting it — so a
model written to `.env` was silently ignored and the hardcoded default always
won. `BYTEZ_API_URL` is deliberately still unparsed: nothing reads it.

### 2. `engines/Digital_Humanities/src/tools/transcription.py` — honest OCR failures

The largest patch, and the one to be careful with on a re-sync: it rewrites the
failure path rather than adding an isolated block.

Upstream caught every exception, printed it, and returned one blanket string —
`[OCR Notice] File '…' received. Configure HF_TOKEN to enable VLM transcription.`
— for every failure mode. An account out of inference credits (HTTP 402) was
therefore indistinguishable from a missing token, and because that notice is a
non-empty `str` it was indistinguishable from extracted text to any caller that
only checked for one. In this platform it was counted as a successful
transcript and piped into the analysis buffer.

- `OcrError(RuntimeError)` carries a stable machine-readable `reason`
  (`credits_exhausted`, `auth`, `not_configured`, `no_provider`, `rate_limited`,
  `not_found`, `unknown`); `_REASON_MESSAGES` holds the human sentence.
- `_classify_hf_error()` reads `exc.response.status_code` first (authoritative
  when the client attached a response) and falls back to substring matching.
  **Both** the raised error and the returned notice are generated from that one
  classifier, so they cannot disagree.
- The fallback chain walks `config.vl_model` then
  `config.vlm_fallback_models`, deduplicated. It **short-circuits on
  account-level errors** (402/401/403, `_ACCOUNT_LEVEL`): those are not
  model-specific, so trying the rest only multiplies the latency of a failure
  that is already decided. `StopIteration`/404 (no provider hosts the model) and
  429 do continue the chain.
- `raise_on_failure: bool = False` is appended to `transcribe_document_image`.
  **The default preserves upstream behaviour exactly** — that is what keeps the
  engine's own callers (`app.py`, `src/cli/batch_transcribe.py`, which pass
  kwargs only) working on a re-sync. This platform passes `True`.
- The `pdftotext` branch still runs after a VLM failure: for a text-layer PDF it
  is a legitimate success, not a consolation prize.

### 3. `engines/yt-media-pipeline/config/settings.py` — anchoring relative paths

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

### 4. `engines/yt-media-pipeline/core/audio/downloader.py` — playlist guard and coarse download progress

Three markers: the guard inside `download_video`, the two helpers it calls
(`_is_playlist_result`, `_playlist_entry_count`), and the progress hook.

`download_video` is the single-file entry point and sets `noplaylist: True`,
but that flag only applies when the URL *also* names a video — yt-dlp's
`extractor/common.py::_yes_playlist` returns early when there is no video id.
A playlist-ONLY URL is therefore expanded and downloaded in full, and
`extract_info` answers with a *playlist* dict. Every template field that dict
lacks renders as the literal `NA` (a playlist has no `%(ext)s`), so
`prepare_filename()` returned `<target dir>/<playlist title>.NA`, the
existence check below it failed for both candidates, and the resulting
`FileNotFoundError` was swallowed by the method's broad handler into a bare
`None`.

The caller could not tell that apart from a private video: `ingest_stream`
reported "downloader returned no path (video unavailable?)" and aborted the run
*after* every entry had been saved. Observed live on a 7-track album harvest
whose files were all on disk.

The guard names the real cause, the entry count and the folder the files went
to, and points at `download_playlist()` — which is what the caller wanted. The
return contract is unchanged (still `str | None`), so no caller needs updating:
a playlist is a caller error, not a failed download.

The ingestion entry point no longer relies on this: `ingest_stream`
(`src/core/ingestion/service.py`) routes playlists to `download_playlist`,
which saves them under a folder named after the playlist. It decides that from
the URL first (`_is_playlist_only_url`: a `list` parameter and no `v`) — the
same rule yt-dlp applies — because `identify_link_type` probes by extracting
the playlist for real, with no `ignoreerrors`, so a single unavailable entry
raised and its "unknown" answer sent the album back down the single-video
path. This patch is the defence for every *other* caller (the agent's
`download_video` tool, `scripts/cli.py`) so that none of them can be misled
the same way again.

**Patch 4 is inert when the engines run standalone**: it only changes what
happens on a playlist result, which upstream also failed to handle.

**Coarse download progress.** `_progress_hook` used to emit the video title and
then return for the rest of the download. It now also emits `⬇ Progress: N%`,
at most once per 5% of bytes, so a listener can move a progress bar during a
single-file download instead of showing the stage entry value until the file is
already on disk. The step avoids one event per chunk (yt-dlp calls the hook
thousands of times for a large file); `_hook_last_pct` resets at the top of
each `download_video`, beside the existing title flag.

This part is **not inert** when the engines run standalone: the GUI queue and
the CLIs now receive the extra lines. No signature, return value or caller
changes; consumers that do not recognise `⬇ Progress:` can ignore it.

### 5. `engines/yt-media-pipeline/core/audio/playlist.py` — playlist entries are numbered

One marker: the `save_name` passed to `download_video` in the entry loop.

yt-dlp names each file after the *entry title*, so a playlist folder came out
in title order — not the order the playlist defines, which for an album is the
track order. Each entry is now saved as `"<position>. <title>"`, the position
padded to the width of the largest one (`max(2, len(str(total)))`): a directory
listing sorts as text, so unpadded `10` lands between `1` and `2` and the
album order is lost from the tenth track on. Ten digits of headroom are not
theoretical — box sets and "full album" uploads are routinely 20–40 entries.

The number is the entry's position in the playlist, not a running count of
successes, so an entry that fails is skipped rather than renumbering the rest:
a gap in the folder names the track that is missing. The name travels through
the `save_name` parameter `download_video` already exposed, and
`sanitize_filename` leaves the `"NN. "` prefix alone — it strips only
`\/:*?"<>|` and *leading* dots.

**Patch 5 is visible when the engines run standalone**: the GUI download queue
and the CLIs get numbered playlist files too, since the numbering lives in
`download_playlist` rather than in this repository's harvest path. No
signature, return value or caller changes.

### 6. `engines/Digital_Humanities/src/{auth,config,ingestion}.py` and `src/tools/{file_manager,terminal}.py` — no scaffolded folder skeleton

Accounts and projects used to be born with identical empty folder trees:
`register_user()` ran `ensure_user_skeleton()` to create `documents`, `graphs`,
`input` and `notes` under the user, `create_project()` created
`documents`/`notes`/`graphs` under every project, and `resolve_project_dir()`
re-created those three on every call (including read-only listings). That
turned every workspace into duplicated boilerplate and re-created folders a
user deleted.

The patch removes the skeleton and makes resolution pure:

- `auth.py`: no `USER_SKELETON_DIRS`/`ensure_user_skeleton`; a registered
  account holds only `.credentials.json`, and a new project is a bare folder.
- `config.py`: `resolve_project_dir()` resolves the path and creates nothing.
- `ingestion.py`: `save_uploaded_files()` creates its `documents/` destination
  on demand.
- `tools/file_manager.py`: a missing project/`rel_path` lists as an empty
  table (instead of falling back to the root), and the ZIP temp dir uses
  `parents=True`.
- `tools/terminal.py`: the sandbox terminal creates only the project root on
  first use.

The host-side counterpart lives in `src/routers/auth.py`:
`POST /api/files/write`, `/api/files/mkdir` and `/api/files/delete` let the
Studio explorer create/delete files and folders inside a project sandbox, and
the boot-time `ensure_all_user_skeletons()` backfill was removed from
`app.py`. Existing non-empty folders are untouched; an empty legacy skeleton
directory is no longer recreated after deletion.

**Patch 6 is inert when the engines run standalone** except that accounts and
projects start empty and writers create their own parent directories.

**Patches 1 and 3 are inert when the engines run standalone** —
`TALOS_PROJECT_ROOT` is set only by this repository, so both no-op without it.

**Patch 2 is not inert, but it is backwards-compatible.** Standalone,
`transcribe_document_image` still returns a string and never raises, because
`raise_on_failure` defaults to false. What changes is the *text* of that string:
a failed OCR names the real cause instead of always blaming `HF_TOKEN`.

The `[OCR Notice]` prefix is therefore load-bearing and is deliberately kept —
upstream's `src/cli/batch_transcribe.py:138` branches on
`text.startswith("[OCR Notice]")`, and the engine's own
`tests/test_transcription.py` asserts the phrase is present. Only the sentence
*after* the prefix changed, and nothing in the engine inspects that. Any caller
that does is the one to update.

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
needed at runtime, and committed — see the negations in `.gitignore`. Everything
else here is moved, never copied, and gitignored; the engines' own copies were
left in place (the roster files exist in both trees on purpose — `yt`'s
`data/` holds 30 git-tracked files and must not be disturbed).

### Symlinks left in the engines

Each moved path has a symlink at its old location so the engines' own apps keep
resolving the same data instead of silently starting empty copies beside it:

| Symlink | Points at |
|---|---|
| `Digital_Humanities/data/users/Panos` | this repo's `data/users/Panos` |
| `Digital_Humanities/output`, `Digital_Humanities/.env` | this repo's `output/`, `.env` |
| `yt-media-pipeline/db`, `yt-media-pipeline/downloads` | this repo's `db/`, `downloads/` |

All six accounts were linked at first (`Panos`, `researcher_alpha`, `Savas`,
`Maya`, `demo`, `alice`). Five were deleted by the account owner on 2026-10-10 —
their links were dangling afterwards and were removed with them, leaving
`Panos` the only live account.

**One known cosmetic cost.** `Digital_Humanities/.gitignore` and
`yt-media-pipeline/.gitignore` ignore their data roots with *trailing-slash*
patterns (`output/`, `db/`, `downloads/`), which git matches against
**directories only**. A symlink is not a directory to git, so the three
directory symlinks now show up as `?? output` (DH) and `?? db`, `?? downloads`
(yt) in those repos' `git status`. That takes them from 8→9 and 9→11 dirty
entries. Nothing is staged, committed or pushed, and no file content changed —
the links are simply visible now.

Removing the links would clear those entries, but at a worse price: the engines
would then create *new, empty* `output/`, `db/` and `downloads/` trees on their
next run, which is the exact divergence this layout exists to prevent. The
one-line fix, if the entries are unwanted, is to drop the trailing slash from
those three patterns in each engine's `.gitignore` — a deliberate edit to the
engines, so it is left to their owner rather than done from here.

## Re-syncing

There is no automated sync, deliberately: the closure is small and the six
patches are the whole divergence. To refresh from upstream:

```bash
cd /home/thinpan/Desktop/py/portfolio/DH_agentic_workflows
rsync -a --exclude=__pycache__ --exclude=*.pyc \
  ../agentic_workflows/Digital_Humanities/src/ \
  engines/Digital_Humanities/src/
rsync -a --exclude=__pycache__ --exclude=*.pyc \
  ../agentic_workflows/yt-media-pipeline/core/ \
  ../agentic_workflows/yt-media-pipeline/agent/ \
  ../agentic_workflows/yt-media-pipeline/config/ \
  ../agentic_workflows/yt-media-pipeline/analytics/ \
  ../agentic_workflows/yt-media-pipeline/exporters/ \
  engines/yt-media-pipeline/
# then: re-apply the [VENDORED PATCH] files, which rsync just overwrote,
# and re-check the excluded-files table above still holds.
```

**rsync overwrites every patched file, and the re-apply is not uniform.**
The `config.py` and `settings.py` patches are self-contained blocks that can be
pasted back onto the new upstream file. The `transcription.py` patch is a
rewrite of the failure path spread across the module, so it has to be
reconstructed against whatever upstream looks like afterwards — the description
in patch 2 above is the specification. Patch 6's changes are small and marked
where they live in `auth.py`, `config.py`, `ingestion.py`, `file_manager.py`
and `terminal.py`; re-apply them after the rsync too.

The safe order is to run the rsync and *then* `git diff engines/`: this
repository tracks `engines/`, so that one diff shows both what upstream changed
and what the re-sync took away. Re-apply from there, and commit before starting
so the pre-re-sync revision stays recoverable.

The engines live in the *sibling* directory `../agentic_workflows/`, not in this
repository's parent — see "Where this repository sits" below.

Then run `./venv/bin/python -m pytest tests/ -q` (expect 485 passed, 13 skipped)
and `./venv/bin/python scripts/verify_backend_imports.py`.

## Verification

- `./venv/bin/python -m pytest tests/ -q` — **485 passed, 13 skipped**
- `./venv/bin/python scripts/verify_backend_imports.py` — all checks pass
- `./venv/bin/python scripts/harness_cli.py --manifest` — the tool catalogue
  loads from the vendored `agent/`
- The app booted on `:7860` and driven as `Panos`: `/api/projects` lists the 5
  real projects, the sandbox terminal `ls`/`cat` read the real transcripts, and
  `download_channel_playlists` dispatches through `TOOL_REGISTRY` in mock
  dry-run mode.
- **The litmus:** after a full session, `git status` in both engine checkouts
  shows no new files and no file modified within the session. The counts are
  the pre-existing local state plus exactly the symlinks documented above —
  **9** in `Digital_Humanities` (baseline 8) and **11** in `yt-media-pipeline`
  (baseline 9). `find -newermt "-3 hours"` is empty in both trees.

## Repaired while moving: the doubled account directories

`Panos` and `alice` ended up one level too deep — `data/users/<user>/<user>/` —
with the real content in the inner directory. **The move caused this.** The
Phase 2 loop ran `mv <engine>/data/users/$u <repo>/data/users/$u` without
checking whether the destination already existed; for these two it did, and `mv`
into an existing directory *nests* instead of replacing:

- `Panos/` — a skeleton (`documents graphs input notes`) had already been created
  in this repository by Phase 1's own verification, which calls
  `resolve_project_dir("Panos", "assembly_deliberation")`; the app's
  `ensure_all_user_skeletons()` completes the shape at boot.
- `alice/` — same, except the skeleton came from the test suite
  (`tests/test_ingestion.py` resolves `alice`/`debate_analysis`).

The other four accounts had no skeleton waiting and moved cleanly, which is the
tell: had the nesting been historical, all six would show it.

> An earlier draft of this section called the nesting pre-existing and cited the
> `YTsinc` checkout as an untouched witness. That was wrong: `~/Desktop/py/YTsinc`
> is a **symlink to `~/Desktop/py/portfolio`**, so it is the same tree and the
> check proved nothing. Kept here so the retracted reasoning is not repeated.

Whichever the cause, the effect was that the account broke outright once the
data was in one place:

- `authenticate_user("Panos", …)` looked at `data/users/Panos/.credentials.json`
  and reported *"User does not exist."*
- `list_user_projects("Panos")` returned `[]`, so the UI showed no projects.
- `get_user_settings_path("Panos")` missed `settings.json`, so the account's
  saved API keys and LLM provider were never loaded.
- The sandbox resolved to an empty skeleton instead of the 251-file workspace
  (`politico`, `assembly_deliberation`, `test_project`, …).

Nothing in the codebase builds a doubled path — every consumer in `src/auth.py`
and `src/auth_keys.py` uses `USERS_DIR / username` — so the nesting came from
the move, not from any code path. It was flattened in place on 2026-10-10:
26 entries merged up, 22 emptied directories pruned, **zero conflicts** (the
outer level held no files). The file count under `data/users/Panos` is 251
before and after. `/tmp/talos-flatten-manifest.txt` records every move.

`alice` was nested the same way but empty at both levels; only the redundant
empty directory was removed. (The account itself was deleted by its owner later
the same day, along with four others — see the symlink table above.)

### Quick Demo account (resolved)

The Quick Demo button in the login page (`frontend/src/components/LoggingPage.tsx`)
used to post the owner's `Panos` / `demo1234`, then fall back to `register` —
which cannot succeed for an existing account (`"Username already exists."`).
`demo1234` is not that account's stored password, so the button reported
*"Invalid password."* It now uses the dedicated `researcher_alpha` demo
profile, registering it on first use; the owner's account and its password are
never involved. The demo profile starts as an empty skeleton, so seed it with
a project if a data-backed demo is wanted.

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
