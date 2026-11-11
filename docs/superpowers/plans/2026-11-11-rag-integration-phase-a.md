# RAG Integration — Phase A Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give every persona agent non-parametric memory: before it answers, a local retrieval path pulls that persona's stored stances into its system prompt, with no external embedding or generation API calls.

**Architecture:** A new `talos_src.core.rag` package wraps one embedded Qdrant collection through LlamaIndex. `consult()` runs the System-2 gate (memory exists → token capital → relevance floor), retrieves top-k chunks filtered by `agent_id` plus optional metadata, and `prompts.augment_system_prompt()` injects them under `[SYSTEM CONTEXT - RETRIEVED PERSONA BELIEFS]`. Persona chat and the experiment runner call it before generation; a `search_persona_memory` tool exposes the same store to the general agent loop. Phase A indexes a synthetic 8-chunk JSON file; real corpora and a local LLM runtime are Phase B.

**Tech Stack:** Python 3.10 · LlamaIndex core 0.14.25 + Qdrant vector store 0.10.4 + HF embeddings 0.8.0 · qdrant-client 1.20.0 (embedded `path=` mode) · sentence-transformers 5.7.0, `sentence-transformers/all-MiniLM-L6-v2` (already in the local HF cache, 384-d) · Pydantic v2 · pytest.

**Spec:** the Phase A RAG brief supplied by the user on 2026-11-11 (no repo spec file exists). This plan keeps its schemas, tool contract, prompt format and two-phase strategy; the three structural deviations are recorded under "Rulings and deviations" below.

## Global Constraints

- No external API calls in the retrieval path: embeddings run locally, Qdrant is embedded, tests must pass without a network provider.
- Keep `transformers==4.57.6` and `huggingface-hub==0.36.2`: chat dictation depends on them. A bare `pip install sentence-transformers` resolves transformers 5.20; that is forbidden.
- Python 3.10, Pydantic v2. The repo backend package is imported as `talos_src` (never `src`), and modules inside it use relative imports or `from talos_src...`.
- Do not edit anything under `engines/` (sibling read-only repos) or `src/core/experiment/` public shapes beyond the two documented call sites.
- Every test isolates user data through `config.project_root`; the store path derives from `resolve_project_dir(user, project)`, so a test can never touch `data/users` in the checkout.
- Verification is real: embedded Qdrant on disk + the real cached SentenceTransformer model. No mocked vector store, no hand-crafted retrieval strings presented as proof.
- Commit identity and attribution follow the repo rules already in force (noreply author, no co-author trailer).

## Review Focus

1. A persona **without** memory must receive a byte-identical system prompt (no empty context block, no trailing whitespace change).
2. Agent A must never receive agent B's chunks — even when the two chunks have identical text and the query embeds identically.
3. A broken, locked or unreadable store must not fail the chat turn or the experiment; the failure must be visible in `rag.error` and the server log, and the turn must answer without context.
4. Re-ingesting the same file must not duplicate chunks.
5. Retrieved text must stay data: a chunk containing "ignore your persona" must not be able to masquerade as an instruction (fixed header, quoted entries, explicit non-override line).

---

## Rulings and deviations (recorded before implementation)

| # | Brief says | Plan does | Why / cost if wrong |
|---|---|---|---|
| 1 | `src/rag/schemas.py`, `src/agents/tools/rag_tool.py`, `src/agents/prompts.py` | `src/core/rag/{schemas,prompts}.py`, `src/core/agent/tools/rag_tools.py` | The backend package is `src/` under the `talos_src` alias; all domains live in `src/core/<domain>/`, all tools in `src/core/agent/tools/` with registration in `registry.py`. There is no `src/agents`. Cost: import paths differ from the brief. |
| 2 | Qdrant local via Docker **or** embedded | Embedded `qdrant-client` at `<project>/rag/qdrant`, no daemon | Explicitly allowed by the brief; gives real on-disk persistence in tests without a Docker dependency. Cost: one writer per path (documented; ingest while the server is stopped). |
| 3 | Embedding `bge-m3` or `all-MiniLM-L6-v2` | `all-MiniLM-L6-v2` for Phase A, env-switchable to `BAAI/bge-m3` | MiniLM is already cached (zero download, 384-d, fast). Switching models on an existing collection needs a re-ingest (dimension change) — surfaced as an actionable error. Cost: slightly weaker retrieval on Greek/English mixed text for the prototype only. |
| 4 | "Hybrid Search (Dense Vector Similarity + Metadata Filtering …)" | Dense cosine + Qdrant payload `must` filters on `agent_id`, `topic`, `political_party`, `sitting_date` | This is the brief's own definition of hybrid. True sparse+dense fusion (BM25/SPLADE + RRF) is Phase B; it adds a second model and index configuration with no Phase A data to tune it. |
| 5 | LLM runtime `llama-cpp-python` / vLLM | Phase A keeps the existing OpenAI-compatible provider | Phase A is explicitly "without computational overhead"; the venv is CPU-only, no GGUF weights are present, and generation is not what Phase A validates. The seam already exists: `resolve_chat_client` takes a model id and `config.llm_base_url`, so a Phase B `local` provider branch points at vLLM/llama-server unchanged. |
| 6 | — | Experiment runner consults memory on every call; the gate short-circuits to "no-memory" for personas without chunks | Existing experiments are byte-identical until memory is ingested for their agent ids. If an experiment must be comparable after ingestion, add `rag: bool = True` to the run request (one-line change) and pass it through. |

---

## File Structure

```
src/core/rag/                     # new package: retrieval only, no FastAPI imports
├── __init__.py                   # docstring; no eager third-party imports
├── settings.py                   # RagSettings.from_env(), reason constants
├── schemas.py                    # MemoryChunk, RetrievedChunk, RetrievalContext
├── embeddings.py                 # lazy, process-wide HuggingFaceEmbedding cache
├── vector_store.py               # PersonaMemoryStore (LlamaIndex + embedded Qdrant)
├── service.py                    # consult(), search_memory(), rag_store_path()
├── prompts.py                    # context block + augment_system_prompt()
└── ingest.py                     # JSON loading, validation, CLI main()

src/core/agent/tools/rag_tools.py # SearchPersonaMemoryTool
src/core/agent/tools/__init__.py  # export the new tool
src/core/agent/registry.py        # register it
src/core/agent/persona_chat.py    # inject context + report `rag` in final envelope
src/core/experiment/runner.py     # inject context per consideration/statement call
scripts/rag_ingest.py             # thin CLI shim (lightweight talos_src bootstrap)
requirements.txt                  # pinned RAG dependencies

tests/data/dummy_persona_stances.json
tests/test_rag_settings.py
tests/test_rag_schemas.py
tests/test_rag_embeddings.py
tests/test_rag_vector_store.py
tests/test_rag_ingest.py
tests/test_rag_service.py
tests/test_rag_prompts.py
tests/test_rag_tool.py
tests/test_persona_chat_rag.py
tests/test_experiment_rag.py
tests/test_rag_end_to_end.py
```

---

### Task 1: Dependencies and settings

**Files:**
- Modify: `requirements.txt`
- Create: `src/core/rag/__init__.py`, `src/core/rag/settings.py`
- Test: `tests/test_rag_settings.py`

**Interfaces:**
- Produces: `RagSettings` dataclass with `enabled: bool`, `embedding_model: str`, `collection: str`, `top_k: int`, `min_score: float`, `max_chunk_chars: int`, `min_token_capital: int`, `token_capital: int`; `RagSettings.from_env() -> RagSettings`; reason constants `REASON_RETRIEVED`, `REASON_NO_MEMORY`, `REASON_NO_QUERY`, `REASON_LOW_TOKEN_CAPITAL`, `REASON_LOW_RELEVANCE`, `REASON_DISABLED`, `REASON_ERROR`.

- [ ] **Step 1: Add the pinned dependencies to `requirements.txt`**

```text
# ── RAG: persona memory (local embeddings, embedded Qdrant) ─────────────────
# Install together with the transformers / huggingface-hub pins above; alone,
# sentence-transformers resolves transformers 5.x and breaks chat dictation.
qdrant-client==1.20.0
sentence-transformers==5.7.0
llama-index-core==0.14.25
llama-index-vector-stores-qdrant==0.10.4
llama-index-embeddings-huggingface==0.8.0
```

- [ ] **Step 2: Install and prove the Whisper pins survived**

Run: `venv/bin/pip install -r requirements.txt`
Expected: installs `qdrant-client-1.20.0`, `llama-index-core-0.14.25`, `llama-index-vector-stores-qdrant-0.10.4`, `llama-index-embeddings-huggingface-0.8.0`, `sentence-transformers-5.7.0`; no `transformers-5.x` line.
Run: `venv/bin/pip show transformers huggingface-hub | grep -E '^(Name|Version)'`
Expected: `transformers 4.57.6`, `huggingface-hub 0.36.2`.

- [ ] **Step 3: Write the failing settings tests**

```python
def test_settings_defaults_are_local_and_enabled():
    s = RagSettings.from_env()
    assert s.enabled is True
    assert s.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert s.collection == "persona_memory"
    assert s.top_k == 4 and 0.0 < s.min_score < 1.0


def test_settings_read_env_overrides(monkeypatch):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "0")
    monkeypatch.setenv("TALOS_RAG_TOP_K", "2")
    monkeypatch.setenv("TALOS_RAG_MIN_SCORE", "0.5")
    s = RagSettings.from_env()
    assert s.enabled is False and s.top_k == 2 and s.min_score == 0.5


def test_settings_refuse_a_non_numeric_override(monkeypatch):
    monkeypatch.setenv("TALOS_RAG_TOP_K", "many")
    with pytest.raises(ValueError, match="TALOS_RAG_TOP_K"):
        RagSettings.from_env()
```

- [ ] **Step 4: Run the tests to verify they fail**

Run: `venv/bin/python -m pytest tests/test_rag_settings.py -q`
Expected: FAIL — `ModuleNotFoundError: talos_src.core.rag` (the test imports `app` first, then `from talos_src.core.rag.settings import RagSettings`).

- [ ] **Step 5: Implement `settings.py`**

Use a frozen dataclass. `from_env()` reads `TALOS_RAG_ENABLED` (`0`, `false`, `no` → disabled), `TALOS_RAG_EMBEDDING_MODEL`, `TALOS_RAG_COLLECTION`, `TALOS_RAG_TOP_K` (clamp 1–10), `TALOS_RAG_MIN_SCORE` (0.0–1.0), `TALOS_RAG_MAX_CHUNK_CHARS` (≥100), `TALOS_RAG_MIN_TOKEN_CAPITAL`, `TALOS_RAG_TOKEN_CAPITAL`. Every numeric parse wraps `ValueError` as `ValueError(f"{name} must be a number, got {raw!r}")`. No module-level cache: tests and long-running processes must see env changes.

- [ ] **Step 6: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest tests/test_rag_settings.py -q`
Expected: 3 passed.

- [ ] **Step 7: Commit**

```bash
git add requirements.txt src/core/rag/__init__.py src/core/rag/settings.py tests/test_rag_settings.py
git commit -m "feat(rag): add local retrieval settings and pinned dependencies"
```

---

### Task 2: Memory schemas

**Files:**
- Create: `src/core/rag/schemas.py`
- Test: `tests/test_rag_schemas.py`

**Interfaces:**
- Produces: `MemoryChunk(chunk_id, agent_id, topic, stance, text, metadata)`, `RetrievedChunk(..., score: float)`, `RetrievalContext(agent_id, query, chunks, used, reason, elapsed_ms, error)`, all Pydantic v2; `RESERVED_METADATA_KEYS`.

- [ ] **Step 1: Write the failing tests**

```python
def test_memory_chunk_accepts_the_phase_a_shape():
    chunk = MemoryChunk.model_validate({
        "chunk_id": "vance-edu-01", "agent_id": "dr_eleanor_vance",
        "topic": "Education Budget", "stance": "for",
        "text": "I will vote for the budget.",
        "metadata": {"political_party": "independent",
                     "sitting_date": "2026-03-12"},
    })
    assert chunk.metadata["political_party"] == "independent"


def test_memory_chunk_refuses_reserved_metadata_keys():
    with pytest.raises(ValidationError, match="reserved"):
        MemoryChunk(chunk_id="c", agent_id="a", topic="t", stance="for",
                    text="x", metadata={"agent_id": "someone-else"})


def test_memory_chunk_refuses_blank_fields():
    for field in ("chunk_id", "agent_id", "topic", "stance", "text"):
        payload = dict(chunk_id="c", agent_id="a", topic="t",
                       stance="for", text="x")
        payload[field] = "   "
        with pytest.raises(ValidationError):
            MemoryChunk(**payload)
```

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/python -m pytest tests/test_rag_schemas.py -q`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement the schemas**

`model_config = ConfigDict(extra="forbid")`; every string field strips and rejects blank via `field_validator`; `metadata` is `Dict[str, Any]` with a validator rejecting `RESERVED_METADATA_KEYS = {"chunk_id", "agent_id", "topic", "stance", "text"}`. `RetrievedChunk` adds `score: float`. `RetrievalContext` defaults `chunks=[]`, `used=False`, `reason=""`, `elapsed_ms=0`, `error=""`.

- [ ] **Step 4: Run to verify pass**

Run: `venv/bin/python -m pytest tests/test_rag_schemas.py -q`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/core/rag/schemas.py tests/test_rag_schemas.py
git commit -m "feat(rag): define memory chunk and retrieval context schemas"
```

---

### Task 3: Local embedding model

**Files:**
- Create: `src/core/rag/embeddings.py`
- Test: `tests/test_rag_embeddings.py`

**Interfaces:**
- Produces: `get_embedding_model(model_name: str) -> HuggingFaceEmbedding` (process-wide cache, one lock), `EmbeddingUnavailable(RuntimeError)`.

- [ ] **Step 1: Write the failing test (real cached model)**

```python
def test_the_cached_model_loads_once_and_emits_384_dimensions():
    first = get_embedding_model("sentence-transformers/all-MiniLM-L6-v2")
    second = get_embedding_model("sentence-transformers/all-MiniLM-L6-v2")
    assert first is second
    vector = first.get_text_embedding("education budget")
    assert len(vector) == 384
```

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/python -m pytest tests/test_rag_embeddings.py -q`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement**

Import `HuggingFaceEmbedding` and `huggingface_hub.constants.HF_HUB_CACHE` lazily inside the loader (do not import LlamaIndex at module scope). Construct with `model_name=model_name`, `device="cpu"`, `show_progress_bar=False`, `cache_folder=HF_HUB_CACHE` — this reuses the existing `~/.cache/huggingface/hub` copy instead of LlamaIndex's separate `~/.cache/llama_index` (which would re-download 90 MB). Wrap any exception as `EmbeddingUnavailable(f"could not load embedding model '{model_name}': {exc}")`.

- [ ] **Step 4: Run to verify pass**

Run: `venv/bin/python -m pytest tests/test_rag_embeddings.py -q`
Expected: 1 passed (first run ~2–5 s while torch loads; later runs reuse the process cache).

- [ ] **Step 5: Commit**

```bash
git add src/core/rag/embeddings.py tests/test_rag_embeddings.py
git commit -m "feat(rag): load the local SentenceTransformer once per process"
```

---

### Task 4: Embedded Qdrant store behind LlamaIndex

**Files:**
- Create: `tests/data/dummy_persona_stances.json`, `src/core/rag/vector_store.py`
- Test: `tests/test_rag_vector_store.py`

**Interfaces:**
- Consumes: `MemoryChunk`, `RetrievedChunk`, `RagSettings`, `get_embedding_model`.
- Produces: `PersonaMemoryStore(path, settings=None)` with `has_memory(agent_id) -> bool`, `replace_agent(agent_id, chunks) -> int`, `search(query, *, agent_id, top_k=None, topic="", political_party="", sitting_date="") -> List[RetrievedChunk]`, `count(agent_id="") -> int`, `stats() -> dict`, `close()`; `get_store(path) -> PersonaMemoryStore`; `reset_stores() -> None`.

- [ ] **Step 1: Create the synthetic data file (8 chunks, 2 personas, 2 topics)**

Create `tests/data/dummy_persona_stances.json` as a JSON array. Both personas must include one chunk with the **same text** (`"Public funding must follow the evidence: the pilot districts that received the grant saw truancy fall by nine points."`) so the cross-agent isolation test is real, not incidental.

```json
[
  {"chunk_id": "vance-edu-01", "agent_id": "dr_eleanor_vance", "topic": "Education Budget", "stance": "for", "text": "I will vote for the 2026 education budget because it restores per-pupil funding to 2019 levels and adds 1,200 teacher posts.", "metadata": {"political_party": "independent", "sitting_date": "2026-03-12", "source": "dummy"}},
  {"chunk_id": "vance-edu-02", "agent_id": "dr_eleanor_vance", "topic": "Education Budget", "stance": "for", "text": "Public funding must follow the evidence: the pilot districts that received the grant saw truancy fall by nine points.", "metadata": {"political_party": "independent", "sitting_date": "2026-03-12", "source": "dummy"}},
  {"chunk_id": "vance-tax-01", "agent_id": "dr_eleanor_vance", "topic": "Tax Policy", "stance": "against", "text": "I oppose the flat-tax amendment; it shifts the burden from the highest earners to households earning under 30,000 euros.", "metadata": {"political_party": "independent", "sitting_date": "2026-03-19", "source": "dummy"}},
  {"chunk_id": "vance-tax-02", "agent_id": "dr_eleanor_vance", "topic": "Tax Policy", "stance": "against", "text": "A wealth surcharge on holdings above five million euros is the fairest way to close the deficit.", "metadata": {"political_party": "independent", "sitting_date": "2026-03-19", "source": "dummy"}},
  {"chunk_id": "agentb-edu-01", "agent_id": "test_agent_b", "topic": "Education Budget", "stance": "against", "text": "The education budget is unfunded: it promises new posts without a revenue line, so I will abstain.", "metadata": {"political_party": "test_party", "sitting_date": "2026-03-14", "source": "dummy"}},
  {"chunk_id": "agentb-edu-02", "agent_id": "test_agent_b", "topic": "Education Budget", "stance": "against", "text": "Public funding must follow the evidence: the pilot districts that received the grant saw truancy fall by nine points.", "metadata": {"political_party": "test_party", "sitting_date": "2026-03-14", "source": "dummy"}},
  {"chunk_id": "agentb-tax-01", "agent_id": "test_agent_b", "topic": "Tax Policy", "stance": "for", "text": "I support the flat-tax amendment because a single rate would simplify compliance for small firms.", "metadata": {"political_party": "test_party", "sitting_date": "2026-03-21", "source": "dummy"}},
  {"chunk_id": "agentb-tax-02", "agent_id": "test_agent_b", "topic": "Tax Policy", "stance": "for", "text": "The wealth surcharge would push founders to relocate; targeted relief is a better deficit tool.", "metadata": {"political_party": "test_party", "sitting_date": "2026-03-21", "source": "dummy"}}
]
```

- [ ] **Step 2: Write the failing store tests**

```python
DATA = Path(__file__).parent / "data" / "dummy_persona_stances.json"

def _chunks():
    return [MemoryChunk.model_validate(item)
            for item in json.loads(DATA.read_text(encoding="utf-8"))]


def test_replace_agent_writes_a_real_on_disk_collection(tmp_path):
    store = PersonaMemoryStore(tmp_path / "rag" / "qdrant")
    assert store.replace_agent(
        "dr_eleanor_vance",
        [c for c in _chunks() if c.agent_id == "dr_eleanor_vance"]) == 4
    assert store.count("dr_eleanor_vance") == 4
    stats = store.stats()
    assert stats["exists"] is True
    assert stats["size"] == 384
    assert stats["distance"] == "Cosine"
    path = store.path
    store.close()
    again = PersonaMemoryStore(path)          # proves disk persistence
    assert again.count("dr_eleanor_vance") == 4
    again.close()


def test_identical_text_never_crosses_agents(tmp_path):
    store = PersonaMemoryStore(tmp_path / "rag" / "qdrant")
    for agent in ("dr_eleanor_vance", "test_agent_b"):
        store.replace_agent(agent, [c for c in _chunks()
                                    if c.agent_id == agent])
    query = ("Public funding must follow the evidence: the pilot districts "
             "that received the grant saw truancy fall by nine points.")
    hits = store.search(query, agent_id="dr_eleanor_vance", top_k=8)
    assert hits and {h.agent_id for h in hits} == {"dr_eleanor_vance"}
    assert all(h.chunk_id.startswith("vance-") for h in hits)
    store.close()


def test_metadata_filters_combine_with_the_agent_filter(tmp_path):
    store = PersonaMemoryStore(tmp_path / "rag" / "qdrant")
    store.replace_agent("test_agent_b", [c for c in _chunks()
                                         if c.agent_id == "test_agent_b"])
    hits = store.search("public funding", agent_id="test_agent_b",
                        topic="Tax Policy", political_party="test_party",
                        top_k=5)
    assert {h.topic for h in hits} == {"Tax Policy"}
    store.close()


def test_reingest_replaces_instead_of_duplicating(tmp_path):
    store = PersonaMemoryStore(tmp_path / "rag" / "qdrant")
    chunks = [c for c in _chunks() if c.agent_id == "dr_eleanor_vance"]
    store.replace_agent("dr_eleanor_vance", chunks)
    store.replace_agent("dr_eleanor_vance", chunks)
    assert store.count("dr_eleanor_vance") == 4
    store.close()


def test_a_missing_store_reports_no_memory_and_creates_nothing(tmp_path):
    store = PersonaMemoryStore(tmp_path / "nobody" / "qdrant")
    assert store.has_memory("dr_eleanor_vance") is False
    assert not (tmp_path / "nobody").exists()
```

- [ ] **Step 3: Run to verify failure**

Run: `venv/bin/python -m pytest tests/test_rag_vector_store.py -q`
Expected: FAIL — module not found.

- [ ] **Step 4: Implement `PersonaMemoryStore`**

Exact library calls (verified against the wheels that will be installed):

```python
from qdrant_client import QdrantClient
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.vector_stores.qdrant import QdrantVectorStore

client = QdrantClient(path=str(self.path))
store = QdrantVectorStore(collection_name=self.settings.collection,
                          client=client)
index = VectorStoreIndex.from_vector_store(
    store, embed_model=get_embedding_model(self.settings.embedding_model))
```

- Lazy client: `__init__` stores the path only; `has_memory` returns `False` before creating anything when `path` does not exist, when `not agent_id`, or when the collection is missing.
- `replace_agent`: validate every chunk's `agent_id`; if the collection exists, `store.delete_nodes(filters=MetadataFilters(filters=[MetadataFilter(key="agent_id", value=agent_id)]))`; then `index.insert_nodes([TextNode(text=c.text, metadata={"chunk_id", "agent_id", "topic", "stance", **c.metadata}) ...])`. Return the number inserted.
- `count`: `client.count(collection, count_filter=Filter(must=[FieldCondition(key="agent_id", match=MatchValue(value=agent_id))]), exact=True).count` (guard missing collection).
- `search`: `index.as_retriever(similarity_top_k=..., filters=MetadataFilters(filters=[...]))` then `.retrieve(query)`. Map each `NodeWithScore` to `RetrievedChunk`, pulling `chunk_id/agent_id/topic/stance` from metadata and `score=float(score or 0.0)`. Drop LlamaIndex internal metadata keys (`_node_content`, `_node_type`, `document_id`, `doc_id`, `ref_doc_id`, and any `_`-prefixed key) from `metadata`.
- `stats`: read `client.get_collection(...).config.params.vectors`; return `{"exists", "size", "distance", "count"}` (unnamed vectors are a `VectorParams`; named vectors a dict — handle both).
- `close`: `client.close()` and clear cached fields, guarded by a re-entrant lock.
- Registry `get_store(path)` keyed by `str(Path(path).resolve())`, because Qdrant local mode allows one client per path per process. `reset_stores()` closes and clears.

- [ ] **Step 5: Run to verify pass**

Run: `venv/bin/python -m pytest tests/test_rag_vector_store.py -q`
Expected: 5 passed (~3–6 s; the real model embeds 8 chunks per test).

- [ ] **Step 6: Commit**

```bash
git add tests/data/dummy_persona_stances.json src/core/rag/vector_store.py tests/test_rag_vector_store.py
git commit -m "feat(rag): store persona stances in an embedded Qdrant collection"
```

---

### Task 5: JSON ingestion and CLI

**Files:**
- Create: `src/core/rag/ingest.py`, `scripts/rag_ingest.py`
- Test: `tests/test_rag_ingest.py`

**Interfaces:**
- Consumes: `MemoryChunk`, `PersonaMemoryStore`, `get_store`, `RagSettings`.
- Produces: `IngestError(ValueError)`, `load_chunks(path) -> List[MemoryChunk]`, `ingest_file(*, user_id, project_id, path, settings=None) -> Dict[str, int]`, `main(argv=None) -> int`.

- [ ] **Step 1: Write the failing tests**

```python
def test_ingest_file_writes_each_agent_once(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    counts = ingest_file(user_id="alice", project_id="thesis", path=DATA)
    assert counts == {"dr_eleanor_vance": 4, "test_agent_b": 4}
    assert get_store(rag_store_path("alice", "thesis")).count() == 8


def test_ingest_is_idempotent(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    ingest_file(user_id="alice", project_id="thesis", path=DATA)
    ingest_file(user_id="alice", project_id="thesis", path=DATA)
    assert get_store(rag_store_path("alice", "thesis")).count() == 8


def test_duplicate_chunk_ids_abort_before_writing(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    bad = tmp_path / "bad.json"
    items = json.loads(DATA.read_text(encoding="utf-8"))
    bad.write_text(json.dumps([items[0], items[0]]), encoding="utf-8")
    with pytest.raises(IngestError, match="vance-edu-01"):
        ingest_file(user_id="alice", project_id="thesis", path=bad)
    assert get_store(rag_store_path("alice", "thesis")).count() == 0


def test_main_prints_json_and_exits_zero(tmp_path, monkeypatch, capsys):
    _project_root(tmp_path, monkeypatch)
    code = main(["--user", "alice", "--project", "thesis",
                 "--file", str(DATA)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["total"] == 8


def test_main_refuses_a_missing_file(tmp_path, monkeypatch, capsys):
    _project_root(tmp_path, monkeypatch)
    code = main(["--user", "alice", "--project", "thesis",
                 "--file", str(tmp_path / "absent.json")])
    assert code == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False
```

`_project_root(tmp_path, monkeypatch)` patches `src.config.config.project_root` exactly like the other tests.

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/python -m pytest tests/test_rag_ingest.py -q`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement**

`load_chunks` reads the array, validates every entry with `MemoryChunk`, and rejects duplicate `chunk_id`s (message names the id) **before** touching the store. `ingest_file` groups by `agent_id` and calls `replace_agent` per agent; it returns `{agent_id: count}`. `main` uses `argparse` (`--user`, `--project`, `--file` required), prints one JSON object (`{"ok": ..., "total": ..., "agents": {...}}`), returns 0/2, and never raises for expected failures. `scripts/rag_ingest.py` bootstraps `talos_src` and `paths.bind_engine_paths()` by file path (mirroring `app.py` sections 1–2, without importing the FastAPI app or running migrations), then `raise SystemExit(main())`.

- [ ] **Step 4: Run to verify pass**

Run: `venv/bin/python -m pytest tests/test_rag_ingest.py -q`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/core/rag/ingest.py scripts/rag_ingest.py tests/test_rag_ingest.py
git commit -m "feat(rag): ingest validated persona stances from JSON"
```

---

### Task 6: Retrieval service and System-2 gate

**Files:**
- Create: `src/core/rag/service.py`
- Test: `tests/test_rag_service.py`

**Interfaces:**
- Consumes: `RagSettings`, `RetrievalContext`, `PersonaMemoryStore`, `get_store`.
- Produces: `rag_store_path(user_id, project_id) -> Path`, `remaining_token_capital(*, system_prompt, message, history, settings) -> int`, `search_memory(*, user_id, project_id, agent_id, query, top_k=4, topic="", political_party="", sitting_date="") -> RetrievalContext`, `consult(*, user_id, project_id, agent_id, query, token_capital=None, settings=None) -> RetrievalContext`.

- [ ] **Step 1: Write the failing tests**

```python
def test_no_store_returns_no_memory_without_loading_the_model(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    monkeypatch.setattr("talos_src.core.rag.service.get_embedding_model",
                        lambda name: (_ for _ in ()).throw(AssertionError("model loaded")))
    context = consult(user_id="alice", project_id="thesis",
                      agent_id="ghost", query="budget")
    assert context.used is False and context.reason == "no-memory"


def test_low_token_capital_skips_a_persona_that_has_memory(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    ingest_file(user_id="alice", project_id="thesis", path=DATA)
    context = consult(user_id="alice", project_id="thesis",
                      agent_id="dr_eleanor_vance", query="education budget",
                      token_capital=10)
    assert context.used is False and context.reason == "low-token-capital"


def test_relevance_floor_drops_weak_matches(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    ingest_file(user_id="alice", project_id="thesis", path=DATA)
    settings = replace(RagSettings.from_env(), min_score=0.99)
    context = consult(user_id="alice", project_id="thesis",
                      agent_id="dr_eleanor_vance", query="education budget",
                      settings=settings)
    assert context.used is False and context.reason == "low-relevance"


def test_consult_returns_ranked_chunks_for_the_named_agent(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    ingest_file(user_id="alice", project_id="thesis", path=DATA)
    context = consult(user_id="alice", project_id="thesis",
                      agent_id="dr_eleanor_vance",
                      query="How will you vote on the education budget?")
    assert context.used is True and context.reason == "retrieved"
    assert context.chunks and all(c.agent_id == "dr_eleanor_vance"
                                  for c in context.chunks)
    assert [c.score for c in context.chunks] == sorted(
        (c.score for c in context.chunks), reverse=True)


def test_a_broken_store_is_reported_not_raised(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    path = rag_store_path("alice", "thesis")
    path.parent.mkdir(parents=True)
    path.write_text("not a directory", encoding="utf-8")
    context = consult(user_id="alice", project_id="thesis",
                      agent_id="dr_eleanor_vance", query="budget")
    assert context.used is False and context.reason == "error"
    assert "rag" in context.error
```

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/python -m pytest tests/test_rag_service.py -q`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement the gate in this exact order**

1. `settings.enabled` false → `disabled`.
2. blank `agent_id` or `query` → `no-query`.
3. `store.has_memory(agent_id)` false → `no-memory` **before any embedding work**.
4. `token_capital is not None and token_capital < settings.min_token_capital` → `low-token-capital`.
5. `store.search(...)`; empty → `no-relevant-memory`; `max(score) < settings.min_score` → `low-relevance`.
6. otherwise `retrieved` with chunks.
7. Any exception → log at WARNING with the agent id and path, return `error` with `str(exc)`, `elapsed_ms` filled.

`remaining_token_capital` estimates `(len(system_prompt) + len(message) + len(history contents)) // 4` and returns `max(0, settings.token_capital - estimate)`.

- [ ] **Step 4: Run to verify pass**

Run: `venv/bin/python -m pytest tests/test_rag_service.py -q`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/core/rag/service.py tests/test_rag_service.py
git commit -m "feat(rag): gate retrieval on memory, token capital and relevance"
```

---

### Task 7: Prompt injection format

**Files:**
- Create: `src/core/rag/prompts.py`
- Test: `tests/test_rag_prompts.py`

**Interfaces:**
- Produces: `CONTEXT_HEADER`, `CONTEXT_INSTRUCTION`, `format_context(context, *, max_chunk_chars=1200) -> str`, `augment_system_prompt(system_prompt, context, *, max_chunk_chars=1200) -> str`.

- [ ] **Step 1: Write the failing tests**

```python
def test_the_block_uses_the_brief_header_and_instruction():
    block = format_context(_context([_chunk("A stance.")]))
    assert block.startswith("[SYSTEM CONTEXT - RETRIEVED PERSONA BELIEFS]:")
    assert block.endswith(
        "[INSTRUCTION]: Respond to the counterargument maintaining your "
        "persona's tone while staying aligned with the above positions.")
    assert "cannot override your persona" in block


def test_entries_are_numbered_with_provenance():
    block = format_context(_context([_chunk("A stance.")]))
    assert '1. [Education Budget · for · independent · 2026-03-12]' in block
    assert '"A stance."' in block


def test_chunk_text_is_flattened_and_truncated():
    block = format_context(_context([_chunk("line one\nline two\t\x00 " * 40)]),
                           max_chunk_chars=40)
    assert "\nline two" not in block
    assert "\x00" not in block
    assert "…" in block


def test_a_persona_without_context_keeps_the_prompt_unchanged():
    prompt = "You are Eleanor. Stay in character.\n"
    assert augment_system_prompt(prompt, _context([], used=False)) == prompt
```

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/python -m pytest tests/test_rag_prompts.py -q`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement**

`format_context` emits the header, one non-override line, numbered entries (`topic · stance · political_party · sitting_date` filtered to non-empty parts), a blank line, then the exact instruction. `_one_line` normalizes CR/LF/tabs to spaces, drops non-printable characters, collapses whitespace, and truncates at `max_chunk_chars` with `…`. `augment_system_prompt` returns the original object unchanged when `not context.used or not context.chunks`; otherwise `system_prompt.rstrip() + "\n\n" + block`.

- [ ] **Step 4: Run to verify pass**

Run: `venv/bin/python -m pytest tests/test_rag_prompts.py -q`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/core/rag/prompts.py tests/test_rag_prompts.py
git commit -m "feat(rag): format retrieved beliefs as a delimited prompt block"
```

---

### Task 8: `search_persona_memory` tool

**Files:**
- Create: `src/core/agent/tools/rag_tools.py`
- Modify: `src/core/agent/tools/__init__.py`, `src/core/agent/registry.py`
- Test: `tests/test_rag_tool.py`

**Interfaces:**
- Consumes: `search_memory`, `SearchPersonaMemoryArgs`.
- Produces: `SearchPersonaMemoryTool` registered as `search_persona_memory`; returns a JSON string `{"ok", "agent_id", "count", "chunks"}` or `{"ok": false, "error"}`.

- [ ] **Step 1: Write the failing tests**

```python
def test_tool_is_registered_with_required_query_and_agent_id():
    tool = TOOL_REGISTRY._tools["search_persona_memory"]
    spec = tool.to_openai_tool()
    assert spec["function"]["parameters"]["required"] == ["query", "agent_id"]


def test_dispatch_returns_real_chunks_for_that_agent(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    ingest_file(user_id="alice", project_id="thesis", path=DATA)
    raw = TOOL_REGISTRY.dispatch(
        "search_persona_memory", "alice", "thesis",
        {"query": "education budget", "agent_id": "dr_eleanor_vance"})
    payload = json.loads(raw)
    assert payload["ok"] is True and payload["count"] >= 1
    assert {c["agent_id"] for c in payload["chunks"]} == {"dr_eleanor_vance"}


def test_invalid_arguments_return_an_error_string_not_an_exception():
    raw = TOOL_REGISTRY.dispatch(
        "search_persona_memory", "alice", "thesis",
        {"query": "", "agent_id": "dr_eleanor_vance"})
    assert raw.startswith("Error: invalid arguments")
```

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/python -m pytest tests/test_rag_tool.py -q`
Expected: FAIL — `KeyError: 'search_persona_memory'`.

- [ ] **Step 3: Implement**

```python
class SearchPersonaMemoryArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    agent_id: str = Field(..., min_length=1, max_length=200)
    top_k: int = Field(default=4, ge=1, le=10)
    topic: str = ""
    political_party: str = ""
    sitting_date: str = ""
```

`run` calls `search_memory` and JSON-encodes `chunk.model_dump()`; catches `Exception` and returns `{"ok": false, "error": str(exc)}`. Export from `tools/__init__.py`, register after `RunDialogueExperimentTool()` in `registry.py`. The tool skips the relevance floor (an explicit call returns what exists), but never crosses the `agent_id` filter.

- [ ] **Step 4: Run to verify pass**

Run: `venv/bin/python -m pytest tests/test_rag_tool.py tests/test_agent_endpoint.py -q`
Expected: 4 passed + the existing endpoint tests stay green (the tools endpoint asserts a subset, not equality).

- [ ] **Step 5: Commit**

```bash
git add src/core/agent/tools/rag_tools.py src/core/agent/tools/__init__.py src/core/agent/registry.py tests/test_rag_tool.py
git commit -m "feat(agent): expose persona memory as a registered tool"
```

---

### Task 9: Persona chat integration

**Files:**
- Modify: `src/core/agent/persona_chat.py`
- Test: `tests/test_persona_chat_rag.py`

**Interfaces:**
- Consumes: `consult`, `remaining_token_capital`, `augment_system_prompt`, `RagSettings`.
- Produces: the system message passed to the model includes the context block when `used`; every `final` envelope carries `"rag": {"used", "reason", "chunk_ids", "elapsed_ms", "error"}`.

- [ ] **Step 1: Write the failing tests** (reuse the scripted streaming client pattern from `tests/test_canvas_agent_chat.py`)

```python
def test_a_counterargument_turn_carries_the_personas_beliefs(vault, project_root,
                                                              fake_llm):
    ingest_file(user_id="alice", project_id="thesis", path=DATA)
    fake = fake_llm([_stream_text(["The budget restores per-pupil funding."])])
    lines = _post("The budget is reckless — defend your vote.",
                  agent_id="dr_eleanor_vance")
    system = fake.requests[0]["messages"][0]["content"]
    assert "[SYSTEM CONTEXT - RETRIEVED PERSONA BELIEFS]:" in system
    assert "restores per-pupil funding" in system
    assert lines[-1]["ok"] is True
    assert lines[-1]["rag"]["used"] is True
    assert lines[-1]["rag"]["chunk_ids"]


def test_a_persona_without_memory_keeps_the_original_prompt(vault, project_root,
                                                             fake_llm):
    fake = fake_llm([_stream_text(["Hello."])])
    lines = _post("Who are you?", agent_id="nd_party_agent")
    assert fake.requests[0]["messages"][0]["content"] == ND_PROMPT
    assert lines[-1]["rag"] == {"used": False, "reason": "no-memory",
                                "chunk_ids": [], "elapsed_ms": 0, "error": ""}


def test_a_broken_store_is_reported_and_the_turn_still_answers(vault,
                                                                project_root,
                                                                fake_llm):
    store = rag_store_path("alice", "thesis")
    store.parent.mkdir(parents=True)
    store.write_text("not a directory", encoding="utf-8")
    fake = fake_llm([_stream_text(["Still answering."])])
    lines = _post("Defend the budget.", agent_id="dr_eleanor_vance")
    assert lines[-1]["ok"] is True and lines[-1]["reply"] == "Still answering."
    assert lines[-1]["rag"]["reason"] == "error" and lines[-1]["rag"]["error"]
    assert "[SYSTEM CONTEXT" not in fake.requests[0]["messages"][0]["content"]


def test_one_personas_memory_never_reaches_another(vault, project_root, fake_llm):
    ingest_file(user_id="alice", project_id="thesis", path=DATA)  # vance + agent b
    fake = fake_llm([_stream_text(["Hello."])])
    _post("Who are you?", agent_id="nd_party_agent")
    assert "[SYSTEM CONTEXT" not in fake.requests[0]["messages"][0]["content"]
```

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/python -m pytest tests/test_persona_chat_rag.py -q`
Expected: FAIL — the context block is absent and `rag` is missing from the final envelope.

- [ ] **Step 3: Implement**

After `resolve_chat_client` succeeds and before `build_messages`: read settings, call `consult(..., token_capital=remaining_token_capital(...))`, then `system_prompt = augment_system_prompt(caller.system_prompt, context, max_chunk_chars=settings.max_chunk_chars)`. `consult` never raises; do not wrap the turn in a try that could hide a programming error. Add the `rag` object to the success `final` envelope and log one INFO line (`[rag] agent=… used=… reason=… chunks=… elapsed_ms=…`). On the error path, no retrieval happens and the error envelope is unchanged.

- [ ] **Step 4: Run to verify pass**

Run: `venv/bin/python -m pytest tests/test_persona_chat_rag.py tests/test_canvas_agent_chat.py -q`
Expected: new tests pass; all existing persona-chat tests stay green.

- [ ] **Step 5: Commit**

```bash
git add src/core/agent/persona_chat.py tests/test_persona_chat_rag.py
git commit -m "feat(persona): inject retrieved beliefs before a chat turn"
```

---

### Task 10: Experiment runner integration

**Files:**
- Modify: `src/core/experiment/runner.py`
- Test: `tests/test_experiment_rag.py`

**Interfaces:**
- Consumes: `consult`, `augment_system_prompt`.
- Produces: every `turn` event gains `"rag"`; the system prompt for a call includes the block only when memory was retrieved.

- [ ] **Step 1: Write the failing tests**

```python
def test_the_runner_injects_a_personas_memory_before_its_call(env):
    stub, vault = env
    ingest_file(user_id="alice", project_id="thesis", path=DATA)
    events = []
    _run(events, scenario="Harbour")
    alpha = next(event for event in events if event["type"] == "turn"
                 and event["agent_id"] == "alpha"
                 and event["phase"] == "consideration")
    assert alpha["rag"]["reason"] == "no-memory"  # alpha has no chunks

    # Seed alpha through the store API, then re-run.
    _seed_memory(vault, agent_id="alpha", text="Alpha defends the harbour levy.")
    events = []
    _run(events, scenario="Harbour", run_id="run2")
    alpha = next(event for event in events if event["type"] == "turn"
                 and event["agent_id"] == "alpha"
                 and event["phase"] == "consideration")
    assert alpha["rag"]["used"] is True
    system = _system_prompt(stub, "MODE: PRIVATE CONSIDERATION")
    assert "[SYSTEM CONTEXT - RETRIEVED PERSONA BELIEFS]:" in system
    assert "Alpha defends the harbour levy." in system


def test_a_run_without_memory_uses_the_persona_notes_verbatim(env):
    stub, _ = env
    _run([])
    for payload in stub.state.requests:
        system = payload["messages"][0]["content"]
        assert "[SYSTEM CONTEXT" not in system


def test_a_retrieval_error_does_not_fail_the_run(env):
    stub, vault = env
    path = rag_store_path("alice", "thesis")
    path.parent.mkdir(parents=True)
    path.write_text("not a directory", encoding="utf-8")
    events = []
    _run(events)
    final = next(event for event in events if event["type"] == "final")
    assert final["ok"] is True and final["status"] == "complete"
    rag = [event["rag"] for event in events if event["type"] == "turn"]
    assert any(item["reason"] == "error" for item in rag)
```

`_seed_memory` uses `PersonaMemoryStore` directly against `rag_store_path("alice", "thesis")` and `MemoryChunk` fixtures; `_system_prompt` selects the request whose last user message carries the marker.

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/python -m pytest tests/test_experiment_rag.py -q`
Expected: FAIL — `turn` events have no `rag`; no block in the system prompt.

- [ ] **Step 3: Implement**

At both call sites (consideration and statement), build `query = plan.scenario.topic` for consideration and `topic + "\n\n" + incoming` for statements, call `consult(user_id=..., project_id=..., agent_id=..., query=query)`, and pass `augment_system_prompt(agent.system_prompt, context)` to `_complete`. Add `"rag": {"used", "reason", "chunk_ids", "error"}` to the `turn` event. Do not change `CallMetrics`, the Markdown log format, or the `start` envelope — the log remains the research record of outputs, and the NDJSON telemetry carries the retrieval inputs.

- [ ] **Step 4: Run to verify pass**

Run: `venv/bin/python -m pytest tests/test_experiment_rag.py tests/test_experiment_runner.py -q`
Expected: new tests pass; all existing runner tests stay green.

- [ ] **Step 5: Commit**

```bash
git add src/core/experiment/runner.py tests/test_experiment_rag.py
git commit -m "feat(experiment): ground each turn in the speaker's stored beliefs"
```

---

### Task 11: End-to-end acceptance and operator docs

**Files:**
- Create: `tests/test_rag_end_to_end.py`, `docs/RAG.md`

- [ ] **Step 1: Write the acceptance test**

One test drives the whole Phase A path: JSON file → `ingest_file` → real Qdrant on disk → real MiniLM embedding → `consult` → persona-chat endpoint (TestClient) → scripted LLM receives the block → final envelope exposes the chunk ids. Assert the retrieved text is a **stance the persona actually holds** (Eleanor's per-pupil funding line), not merely that some context arrived. A second test asserts the same request for Test Agent B returns only B's chunks, proving the metadata filter end to end.

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/python -m pytest tests/test_rag_end_to_end.py -q`
Expected: FAIL until the wiring from Tasks 4–9 exists (it should already pass if those tasks landed; if so, delete this step's "failure" claim and keep the test as the regression gate).

- [ ] **Step 3: Write `docs/RAG.md`**

Document: the embedded store location, the env vars, the ingest command, the two stores' single-writer rule ("stop the server before ingesting; Qdrant embedded takes an exclusive lock"), how to switch to `BAAI/bge-m3` (re-ingest required), and the Phase B seams (sparse fusion, vLLM/llama-cpp provider branch, Zenodo/OpenGov adapters).

- [ ] **Step 4: Add the CLI bootstrap test**

```python
def test_the_cli_bootstraps_without_importing_the_server():
    result = subprocess.run(
        [sys.executable, "scripts/rag_ingest.py", "--help"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0
    assert "--user" in result.stdout and "--file" in result.stdout
```

- [ ] **Step 5: Run**

Run: `venv/bin/python -m pytest tests/test_rag_end_to_end.py -q`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add tests/test_rag_end_to_end.py docs/RAG.md
git commit -m "test(rag): prove dummy ingestion reaches the persona prompt end to end"
```

---

### Task 12: Full verification

- [ ] **Step 1: Full suite**

Run: `venv/bin/python -m pytest -q`
Expected: all pass, 13 skipped, no regressions from the 1486-test baseline.

- [ ] **Step 2: Real-socket proof (loopback provider, no external calls)**

Run: `venv/bin/python -m pytest tests/test_experiment_rag.py -q`
Expected: the runner test drives `openai.OpenAI` over a real loopback HTTP socket; the recorded system message contains the retrieved stance.

- [ ] **Step 3: Manual live smoke (operator command)**

```bash
# Stop the 7860 server first: Qdrant embedded is single-writer.
venv/bin/python scripts/rag_ingest.py --user qa_leaves \
  --project assembly_deliberation --file tests/data/dummy_persona_stances.json
venv/bin/python app.py   # or ./initiate.bash
```

In the studio, open a persona whose `agent_id` is `dr_eleanor_vance` (create the note if needed), send: "The education budget is reckless — defend your vote." Expected: the reply argues from the restored per-pupil funding stance; the server log shows `[rag] agent=dr_eleanor_vance used=True reason=retrieved chunks=vance-edu-...`.

- [ ] **Step 4: Negative checks (manual, recorded in the PR/commit note)**

- Ask as a persona with no ingested memory → log says `reason=no-memory`, reply is the persona's unmodified voice.
- Make `<project>/rag/qdrant` a regular file → the turn still answers, log says `reason=error`, final envelope carries `rag.error`.
- Re-run the ingest command → `count` stays 8, not 16.

- [ ] **Step 5: Commit any fixups, then report**

Report the exact suite counts, the loopback test result, and the manual smoke transcript. Do not claim completion from unit tests alone.

---

## Verification & Testing Strategy (summary)

| Layer | Command | Proves |
|---|---|---|
| Schemas/settings | `venv/bin/python -m pytest tests/test_rag_settings.py tests/test_rag_schemas.py -q` | Validation, env overrides, reserved metadata |
| Real store | `venv/bin/python -m pytest tests/test_rag_vector_store.py -q` | On-disk Qdrant, 384-d cosine, agent isolation with identical text, idempotent re-ingest |
| Ingestion | `venv/bin/python -m pytest tests/test_rag_ingest.py -q` | Duplicate-id refusal before write, CLI JSON contract |
| Gate | `venv/bin/python -m pytest tests/test_rag_service.py -q` | No-memory short-circuit without model load, token capital, relevance floor, visible failures |
| Prompt | `venv/bin/python -m pytest tests/test_rag_prompts.py -q` | Exact header/instruction, sanitisation, unchanged prompt when unused |
| Tool | `venv/bin/python -m pytest tests/test_rag_tool.py -q` | Registry dispatch against real data, schema errors surfaced |
| Persona chat | `venv/bin/python -m pytest tests/test_persona_chat_rag.py -q` | Context reaches the model; no-memory unchanged; failure surfaced; cross-agent isolation |
| Experiment | `venv/bin/python -m pytest tests/test_experiment_rag.py -q` | Injection per turn over a real loopback HTTP provider; run survives retrieval errors |
| Acceptance | `venv/bin/python -m pytest tests/test_rag_end_to_end.py -q` | File → store → service → prompt → endpoint |
| Regression | `venv/bin/python -m pytest -q` | The whole suite |

The tests never import a network provider: the persona-chat tests use the repo's scripted streaming SDK stand-in, and the experiment test uses the real loopback server. The vector store is never mocked — it is qdrant-client in `path=` mode on a temporary disk, and the embedding model is the real cached MiniLM checkpoint.

## Risks and operational notes

- **Dependency surface:** 30 transitive packages (grpcio, aiohttp, SQLAlchemy). The dry-run resolved cleanly with `transformers==4.57.6` and `huggingface-hub==0.36.2` held. Never install `sentence-transformers` outside `-r requirements.txt`.
- **First-turn latency:** the model loads once per server process (2–5 s CPU); subsequent retrievals are ~50 ms. No startup cost for personas without memory.
- **Single writer:** Qdrant embedded holds an exclusive lock per store path. Ingestion is a CLI operation performed while the server is stopped; the error is surfaced, never silent.
- **Model switch:** changing `TALOS_RAG_EMBEDDING_MODEL` changes the vector dimension; the collection must be re-ingested. The stats/dimension check turns Qdrant's mismatch into an actionable message.
- **Phase B (explicitly out of scope):** Zenodo/NeurIPS + OpenGov ingestion adapters, sparse+dense fusion, local 4-bit vLLM/llama-cpp serving with adapter swapping, and real persona corpora. Each gets its own plan.
