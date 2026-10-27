# The notebook venv schema

What a virtual environment needs in order to run both this platform's backend
**and** an `.ipynb` that drives it. The interpreter is `venv/` — the same one
`app.py` serves from. Everything here is verified against it, not derived from
`requirements.txt` alone: `requirements.txt` records intent, this file records
what is actually imported, from where, and whether the import happens when a
module loads or only when a feature is used.

Companion notebook: [`../EDA.ipynb`](../EDA.ipynb) — the executable form of this
document. Its §1 imports every package in the tables below and prints the
versions, so drift shows up as a diff rather than as a mystery at runtime.

## One venv, not two

A notebook that drives the backend has to run on the **identical interpreter**
the backend runs on. A second environment would be a second set of versions, and
any result it produced would describe that environment rather than this
application. It would also duplicate the expensive part of the install — torch,
whisper and the spaCy model are roughly 3 GB — to gain nothing.

So the notebook layer is added to the existing `venv/`. `.vscode/settings.json`
already points at `venv/bin/python`, and `venv/` is gitignored, so no
configuration changes are involved.

`requirements-notebook.txt` is therefore a **superset** of `requirements.txt`
(it includes it with `-r`), never a replacement. Notebook dependencies stay out
of `requirements.txt` so that a production install does not pull in a kernel.

## What "required" means here

The single most useful distinction in this document, and the one `requirements.txt`
cannot express: **when** a package is imported.

| | Meaning | Symptom if absent |
|---|---|---|
| **Module-scope** | Imported at the top of a file the app loads during startup. | The module — often the whole router or engine — fails to import. Startup breaks. |
| **Function-local** | Imported inside a function body, reached only when that feature runs. | The app starts and serves normally. The failure arrives only when the feature is used, as an `ImportError` at the call site. |

Both kinds must be installed for a fully working platform. They fail very
differently, though, and a function-local package is easy to leave out of a
fresh environment without noticing until someone clicks the button that needs it.

## The suite

Versions are what `venv/` resolved to on 2026-10-13, Python 3.10.12.

### Web service

| Package | Version | Imported at | Kind |
|---|---|---|---|
| `fastapi` | 0.115.2 | `src/routers/auth.py:10` | module-scope |
| `starlette` | 0.37.2 | `src/routers/ingest.py:13` | module-scope |
| `uvicorn` | 0.53.0 | `app.py:17` | module-scope |
| `python-multipart` | 0.0.32 | not imported directly | transitive |

`python-multipart` has no `import multipart` anywhere in this repository. It is
required nonetheless: Starlette imports it internally to parse `multipart/form-data`,
which every file-upload route uses. It is listed because it is a genuine runtime
requirement that no amount of searching this codebase will explain.

### Data and knowledge graph

| Package | Version | Imported at | Kind |
|---|---|---|---|
| `pandas` | 2.3.3 | `src/core/ingestion/service.py:16` | module-scope |
| `numpy` | 2.2.6 | `engines/.../tools/statistics.py:14` | module-scope |
| `rdflib` | 7.6.0 | `src/core/discourse_graph/ontology.py:36` | module-scope |
| `pyvis` | 0.3.2 | `engines/Digital_Humanities/src/visualizer.py:148` | function-local |
| `networkx` | 3.4.2 | `engines/Digital_Humanities/src/tools/graph.py:107` | function-local |

`pyvis` is function-local but not optional — it is what renders the RDF canvas.
It sits behind a lazy import so that importing `visualizer` stays cheap; the
import cost is paid on the first render instead.

### Engines

| Package | Version | Imported at | Kind |
|---|---|---|---|
| `openai` | 2.41.0 | `engines/Digital_Humanities/src/pipeline.py:20` | module-scope |
| `pydantic` | 2.13.4 | `src/core/agent/registry.py:10` | module-scope |
| `pydantic-settings` | 2.15.0 | `engines/yt-media-pipeline/config/settings.py:16` | module-scope |
| `scipy` | 1.15.3 | `engines/.../tools/statistics.py:16` | module-scope |
| `scikit-learn` | 1.7.2 | `engines/.../tools/statistics.py:18` | module-scope |
| `spacy` | 3.8.14 | `engines/.../tools/linguistics.py:14` | module-scope |
| `en_core_web_sm` | 3.8.0 | via `spacy.load()` | runtime data |
| `PyYAML` | 6.0.3 | `engines/.../tools/obsidian.py:15` | module-scope |
| `yt-dlp` | 2026.8.19 | `app.py:44` | module-scope |
| `torch` | 2.14.0+cpu | `engines/.../analytics/sentiment.py:105` | function-local |
| `openai-whisper` | 20250625 | `engines/.../core/audio/transcriber.py:38` | function-local |
| `transformers` | — | `engines/.../analytics/sentiment.py:101` | function-local, **not installed** |
| `emoji` | — | `engines/.../analytics/sentiment.py:45` | function-local, **not installed** |
| `huggingface-hub` | 0.36.2 | `engines/.../tools/transcription.py:188` | function-local |
| `mutagen` | 1.48.1 | `engines/.../core/audio/metadata.py:41` | function-local |

`en_core_web_sm` is not importable and has no import site: `linguistics.py:56`
reaches it through `spacy.load(config.spacy_model)`. It is installed from its
wheel URL in `requirements.txt` and would fail as a missing model, not a missing
module.

`torch` and `openai-whisper` are the two heaviest packages in the environment and
neither is imported at module scope — a fact worth knowing before concluding they
are dispensable, because they are what ASR and sentiment classification run on.

### Notebook layer

| Package | Version | Why |
|---|---|---|
| `ipykernel` | 7.3.0 | The kernel VS Code connects to. Registers as `talos-backend`. |
| `nbformat` | 5.11.1 | Reads and writes the `.ipynb` format itself. |
| `nbclient` | 0.11.0 | Headless cell execution; used by nbconvert. |
| `nbconvert` | 7.17.2 | The `--execute` driver that makes CI-style notebook verification possible. |

`ipykernel` is what a human needs; `nbclient`/`nbconvert` are what a *check*
needs. Without the second pair a notebook can only be verified by opening it,
which is not verification.

### EDA layer

| Package | Version | Imported at | Kind |
|---|---|---|---|
| `matplotlib` | 3.10.9 | `engines/.../analytics/eda.py:18` | module-scope |
| `seaborn` | 0.13.2 | `engines/.../analytics/eda.py:25` | module-scope |

Both are module-scope in `analytics/eda.py` — but see the gap below: that module
cannot be imported from this checkout at all, so neither is currently reached
through it. The notebook imports them directly.

### Optional — deliberately not installed

| Package | Site | Why it can be absent |
|---|---|---|
| `duckdb` | `engines/yt-media-pipeline/core/persistence.py:100` | Inside `DuckDBBackend.__init__`. Only an analytics backend that nothing here selects. |
| `convokit` | `engines/Digital_Humanities/src/tools/conversation.py:112` | Inside a `try` block; the tool degrades without it. |
| `openpyxl` | — | Only needed by the engines' `to_excel` export paths, which this platform does not call. |

### Installed but unused

| Package | Finding |
|---|---|
| `python-dotenv` | **Imported nowhere** in `src/`, `engines/`, `scripts/`, `app.py` or `tests/`. `config.load_env()` (`engines/Digital_Humanities/src/config.py:138`) parses `.env` itself. The entry is vestigial. |

## Install

```bash
# 1. Interpreter — use /usr/bin/python3, NOT conda's python3
/usr/bin/python3 -m venv venv

# 2. torch first, from the CPU wheel index (the default index pulls CUDA wheels)
venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3. The suite + the notebook layer in one resolution
venv/bin/python -m pip install -r requirements-notebook.txt

# 4. Register the kernel inside the venv, so nothing lands in ~/.local
venv/bin/python -m ipykernel install --prefix venv --name talos-backend \
    --display-name "Talos Backend (venv)"
```

Step 4 writes `venv/share/jupyter/kernels/talos-backend/kernel.json`, holding an
**absolute** path to `venv/bin/python`. `--prefix venv` rather than the default
`--user`: the kernel then belongs to the environment it describes, and deleting
`venv/` removes it.

Adding the notebook layer to an existing backend venv installs 29 packages and
**moves nothing that is already there** — verified by a `pip --dry-run` against
the 126 installed backend packages, which reported zero overlap.

## The notebook bootstrap contract

The part that is non-obvious, and the reason a plain `import` does not work.
`app.py` and `tests/conftest.py` both do this; a notebook must too.

```python
# 1. Load this repo's own src/ under the alias `talos_src` — by file path,
#    because that needs nothing on sys.path yet.
spec = importlib.util.spec_from_file_location(
    "talos_src", ROOT / "src" / "__init__.py",
    submodule_search_locations=[str(ROOT / "src")],
)
module = importlib.util.module_from_spec(spec)
sys.modules["talos_src"] = module
spec.loader.exec_module(module)

# 2. Only then bind the engine roots onto sys.path.
from talos_src import paths
paths.bind_engine_paths()
```

Two constraints, both load-bearing:

- **The alias is not cosmetic.** `bind_engine_paths()` prepends
  `engines/Digital_Humanities` and `engines/yt-media-pipeline` to `sys.path`, and
  the name `src` on that path belongs to Digital_Humanities. This repository's
  package would be shadowed by the engine's. Hence `talos_src`.
- **Load first, bind second.** `src/paths.py` must be importable *before* the
  engines are on `sys.path`; reversing the two is a circular-import trap.

`bind_engine_paths()` also sets `TALOS_PROJECT_ROOT`, which is what points the
engines at *this* repository's `data/`, `db/` and `output/` rather than at their
own checkouts. A notebook that skips it will happily read the wrong data.

## Known gaps

Measured while building the companion notebook, not inherited from a backlog.

**`analytics.statistics` cannot be imported from this checkout.**
`engines/yt-media-pipeline/analytics/statistics.py:17` does
`from data.party_mappings import CANONICAL_PARTIES, ELECTION_PARTY_MAP,
POLL_PARTY_MAP` at module scope, and that module was **never vendored** — it
exists only in the canonical engine checkout. The engine's party-mapping
statistics are therefore unreachable here. This is a real hole in the vendored
runtime closure and is documented rather than patched: hand-writing a stand-in
would silently diverge from the engine, which is the failure mode
`docs/VENDORED.md` exists to prevent.

Because that import fails first, it also masks the `seaborn` requirement behind
it — `analytics/eda.py` imports `analytics.statistics`, so `eda.py` cannot be
imported either, even with seaborn installed. Installing seaborn is necessary
and not sufficient.

**`analytics.eda` forces `matplotlib.use("Agg")` at import** (line ~18). Any
process that imports it is pinned to the non-interactive Agg canvas for its whole
lifetime, so plots stop rendering inline afterward. Plot through matplotlib or
seaborn directly unless that module is being changed deliberately.

**The default token pattern cannot read this repository's corpora.**
`compute_log_odds_ratio` and `compute_corpus_divergence` default to
`token_pattern=r"(?u)\b[a-zA-Z]{3,}\b"`, while every transcript under
`data/users/.../documents/` is Greek. The default matches zero tokens and raises
`EmptyCorpusError`. A Unicode letter class is required —
`r"(?u)\b[^\W\d_]{3,}\b"` — and `stop_words="english"` must be switched off.
The notebook demonstrates both the failure and the working call.

## Verification

- `venv/bin/python scripts/verify_backend_imports.py` — **5/5 PASS**, unchanged
  after the notebook layer was installed.
- `venv/bin/python -m pip install --dry-run -r requirements-notebook.txt` —
  **zero overlap** with the 126 backend packages: nothing existing is moved.
- Headless end-to-end, the check that matters:
  `venv/bin/python -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=talos-backend app_uses/EDA.ipynb`
  → exit 0, all 10 code cells executed, one `image/png` output. An import-only
  smoke test would not have caught the Greek token failure; executing the cells
  does.
- The notebook's own assertion: cell 1 prints
  `venv/bin/python` and asserts it is under `ROOT/venv`. If the kernel is wrong,
  the notebook fails at the first cell rather than producing plausible numbers
  from the wrong environment.
- Manual: open `app_uses/EDA.ipynb` in VS Code, select **Talos Backend (venv)**,
  Run All.
