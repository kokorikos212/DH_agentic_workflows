#!/usr/bin/env python3
"""Phase 2 / Subagent 2 — ``twin_voter_client``.

Structured, resumable batch querying of the six pre-cutoff digital twins over
the reverse questions extracted by Subagent 1.

Strict rules enforced here:
- Local endpoints only (``resolve_lab_backend`` enforces the allowlist).
- Each twin retrieves *only* from its own pre-cutoff embedded Qdrant store
  (temporal cutoff 2023-05-10, audited in ``AUDIT.json``).
- If retrieval is missing or below ``--min-score`` the row is ``UNSUPPORTED``
  with ``stance: null`` and the LLM is never called (never defaults to
  ``NEUTRAL`` / 0.0).
- If the model itself judges the retrieved evidence insufficient, its
  ``UNSUPPORTED`` + ``stance: null`` answer is preserved.
- Every row satisfies the exact output contract; checkpoint + per-batch files
  make runs resumable; the merged ``twin_votes.jsonl`` is written atomically.

Usage examples::

    python runs/phase2_polarity_eval/twin_voter_client.py --mode self_only \
        --batch-size 4 --workers 5 --min-score 0.40 --top-k 4

    python runs/phase2_polarity_eval/twin_voter_client.py --mode full_matrix \
        --per-theme 6 --batch-size 4 --workers 5

    python runs/phase2_polarity_eval/twin_voter_client.py --finalize-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Bind the vendored engine roots before any ``from src...`` import.  Without
# this, ``src.core.rag`` loads the repository-root CLI shim package and later
# ``answer_reframing_pipeline.endpoints`` cannot find ``src.auth_keys``.
try:
    from answer_reframing_pipeline import ensure_talos_src as _ensure_talos_src

    _ensure_talos_src()
    from talos_src import paths as _talos_paths

    _talos_paths.bind_engine_paths()
except Exception:  # pragma: no cover - imported in offline test contexts
    pass

OUTPUT_DIR = PROJECT_ROOT / "runs" / "phase2_polarity_eval"
INPUT_PATH = OUTPUT_DIR / "extracted_questions.jsonl"
VOTES_PATH = OUTPUT_DIR / "twin_votes.jsonl"
MANIFEST_PATH = OUTPUT_DIR / "twin_voting_manifest.json"
RETRIEVAL_CACHE_PATH = OUTPUT_DIR / "retrieval_cache.json"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoint"
STATE_PATH = CHECKPOINT_DIR / "twin_voter_state.json"
BATCH_DIR = OUTPUT_DIR / "twin_vote_batches"

PROMPTS_DIR = (
    PROJECT_ROOT
    / "data"
    / "users"
    / "Panos"
    / "projects"
    / "00.basline_experiment"
    / "data"
    / "personas"
    / "prompts_el"
)
RAG_ROOT = (
    PROJECT_ROOT
    / "data"
    / "archives"
    / "backups"
    / "temporal_cutoff_20230509"
    / "data"
    / "users"
    / "Panos"
    / "agents"
)
AUDIT_PATH = (
    PROJECT_ROOT
    / "data"
    / "archives"
    / "backups"
    / "temporal_cutoff_20230509"
    / "AUDIT.json"
)
CUTOFF_DATE = "2023-05-10"

LEADERS = [
    "mitsotakis",
    "tsipras",
    "androulakis",
    "koutsoumpas",
    "velopoulos",
    "varoufakis",
]
THEMES = ["R1", "R2", "R3", "R4", "R5", "R6"]
VOTES = ("YES", "NO", "NEUTRAL", "UNSUPPORTED")
MODES = ("self_only", "full_matrix")

TWIN_AGENT_IDS: Dict[str, str] = {
    "mitsotakis": "kyriakos_mitsotakis_agent",
    "tsipras": "alexis_tsipras_agent",
    "androulakis": "nikos_androulakis_agent",
    "koutsoumpas": "dimitrios_koutsoumpas_agent",
    "velopoulos": "kyriakos_velopoulos_agent",
    "varoufakis": "gianis_varoufakis_agent",
}

DEFAULT_MODELS: Dict[str, str] = {
    "gemma": "RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic",
    "qwen": "Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM",
}

STATE_SCHEMA = "twin_voter_state_v1"
BATCH_SCHEMA = "twin_vote_batch_v1"
CACHE_SCHEMA = "twin_voter_retrieval_cache_v1"
MANIFEST_SCHEMA = "twin_voting_manifest_v1"

REQUIRED_ROW_FIELDS = (
    "question_id",
    "source_leader",
    "target_twin",
    "theme",
    "vote",
    "stance",
    "rationale",
    "rag_ids",
    "retrieval_max_score",
)

GATED_RATIONALE_NO_CHUNKS = (
    "Δεν ανακτήθηκε σχετική προ-αποκοπής τεκμηρίωση από τη μνήμη του "
    "ψηφιακού διδύμου."
)
GATED_RATIONALE_BELOW_SCORE = (
    "Δεν βρέθηκε επαρκώς σχετική προ-αποκοπής τεκμηρίωση στη μνήμη του "
    "ψηφιακού διδύμου (χαμηλή ομοιότητα ανάκτησης)."
)
INVALID_OUTPUT_RATIONALE = (
    "Μη έγκυρη έξοδος του μοντέλου μετά από επαναλήψεις· δεν καταγράφεται "
    "στάση."
)
MODEL_CALL_FAILED_RATIONALE = (
    "Αποτυχία κλήσης του μοντέλου μετά από επαναλήψεις· δεν καταγράφεται "
    "στάση."
)
RETRIEVAL_ERROR_RATIONALE = (
    "Αποτυχία ανάκτησης από τη μνήμη του ψηφιακού διδύμου· δεν καταγράφεται "
    "στάση."
)

# Scripts other than Greek/Latin in rationale/query fields are rejected.
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0400-\u052F\u0590-\u05FF\u0600-\u06FF\u0700-\u074F"
    r"\u0900-\u097F\u0980-\u09FF\u0E00-\u0E7F\u3040-\u30FF"
    r"\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF]"
)
_GREEK_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")
_LABEL_RE = re.compile(r"^C\d+$")


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(
        f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    )
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    text = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False)
    atomic_write_text(path, text + "\n")


def jsonl_text(rows: Sequence[Dict[str, Any]]) -> str:
    return "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in rows
    )


def atomic_write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    atomic_write_text(path, jsonl_text(rows))


def load_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def rel_to_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def even_spread(items: Sequence[Any], limit: int) -> List[Any]:
    """Deterministically pick ``limit`` items spread across the sequence."""
    if limit <= 0 or limit >= len(items):
        return list(items)
    n = len(items)
    indices: List[int] = []
    seen = set()
    for i in range(limit):
        idx = int(round(i * (n - 1) / max(1, limit - 1)))
        if idx not in seen:
            seen.add(idx)
            indices.append(idx)
    # Fill any gaps caused by rounding duplicates.
    cursor = 0
    while len(indices) < limit and cursor < n:
        if cursor not in seen:
            seen.add(cursor)
            indices.append(cursor)
        cursor += 1
    return [items[i] for i in sorted(indices)]


def key_for(mode: str, question_id: str, target_twin: str) -> str:
    return f"{mode}::{question_id}::{target_twin}"


def parse_key(key: str) -> Tuple[str, str, str]:
    parts = key.split("::")
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    if len(parts) == 2:  # legacy self_only keys
        return "self_only", parts[0], parts[1]
    return "", "", ""


# ---------------------------------------------------------------------------
# Input loading and task construction
# ---------------------------------------------------------------------------


def load_extracted_questions(path: Path = INPUT_PATH) -> List[Dict[str, Any]]:
    rows = load_jsonl(path)
    if not rows:
        raise RuntimeError(f"no extracted questions found at {path}")
    seen = set()
    for index, row in enumerate(rows):
        qid = row.get("question_id")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"extracted row {index} lacks question_id")
        if qid in seen:
            raise ValueError(f"duplicate question_id in input: {qid}")
        seen.add(qid)
        for field in ("source_leader", "theme", "reverse_question",
                      "ideological_salience", "real_stance"):
            if field not in row:
                raise ValueError(f"extracted row {qid} lacks {field}")
        if row["source_leader"] not in LEADERS:
            raise ValueError(
                f"unknown source_leader {row['source_leader']!r} in {qid}"
            )
        if row["theme"] not in THEMES:
            raise ValueError(f"unknown theme {row['theme']!r} in {qid}")
    return rows


def select_full_matrix_questions(
    extracted_rows: Sequence[Dict[str, Any]], per_theme: int
) -> List[Dict[str, Any]]:
    """Top ``per_theme`` highest-salience questions per theme.

    Deterministic: ``ideological_salience`` descending, then ``question_id``
    ascending.
    """
    if not (5 <= int(per_theme) <= 8):
        raise ValueError("--per-theme must be between 5 and 8")
    selected: List[Dict[str, Any]] = []
    for theme in THEMES:
        pool = [r for r in extracted_rows if r["theme"] == theme]
        pool.sort(
            key=lambda r: (-float(r["ideological_salience"]), str(r["question_id"]))
        )
        selected.extend(pool[: int(per_theme)])
    # Stable theme order, deterministic within theme.
    return selected


def full_matrix_sample_definition(
    extracted_rows: Sequence[Dict[str, Any]], per_theme: int
) -> Dict[str, Any]:
    if not (5 <= int(per_theme) <= 8):
        raise ValueError("--per-theme must be between 5 and 8")
    sample: Dict[str, List[str]] = {}
    for theme in THEMES:
        pool = [r for r in extracted_rows if r["theme"] == theme]
        pool.sort(
            key=lambda r: (-float(r["ideological_salience"]), str(r["question_id"]))
        )
        sample[theme] = [str(r["question_id"]) for r in pool[: int(per_theme)]]
    return {
        "per_theme": int(per_theme),
        "sampling_rule": (
            "Per theme R1..R6: sort by ideological_salience descending, "
            "tie-break question_id ascending; take top --per-theme (5-8)."
        ),
        "sample_question_ids_by_theme": sample,
        "total_sampled_questions": sum(len(v) for v in sample.values()),
        "expected_rows_with_six_twins": sum(len(v) for v in sample.values()) * len(LEADERS),
    }


def build_tasks(
    extracted_rows: Sequence[Dict[str, Any]],
    mode: str,
    per_theme: int,
) -> List[Dict[str, Any]]:
    """Build deterministic (question x target twin) task records."""
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode}")
    tasks: List[Dict[str, Any]] = []
    if mode == "self_only":
        for row in extracted_rows:
            tasks.append({
                "mode": "self_only",
                "question_id": str(row["question_id"]),
                "source_leader": row["source_leader"],
                "target_twin": row["source_leader"],
                "theme": row["theme"],
                "reverse_question": row["reverse_question"],
                "ideological_salience": row.get("ideological_salience"),
                "claim_category": row.get("claim_category"),
                "real_stance": row.get("real_stance"),
                "source_turn_id": row.get("source_turn_id"),
            })
    else:
        sample = select_full_matrix_questions(extracted_rows, per_theme)
        for row in sample:
            for twin in LEADERS:
                tasks.append({
                    "mode": "full_matrix",
                    "question_id": str(row["question_id"]),
                    "source_leader": row["source_leader"],
                    "target_twin": twin,
                    "theme": row["theme"],
                    "reverse_question": row["reverse_question"],
                    "ideological_salience": row.get("ideological_salience"),
                    "claim_category": row.get("claim_category"),
                    "real_stance": row.get("real_stance"),
                    "source_turn_id": row.get("source_turn_id"),
                })
    return tasks


# ---------------------------------------------------------------------------
# Retrieval cache
# ---------------------------------------------------------------------------


def _retrieval_cache_key(
    question_id: str, target_twin: str, query: str, top_k: int
) -> str:
    return (
        f"{question_id}::{target_twin}::k{int(top_k)}::"
        f"{sha256_text(query)[:12]}"
    )


def load_retrieval_cache(path: Path = RETRIEVAL_CACHE_PATH) -> Dict[str, Any]:
    cache = load_json(path)
    if not isinstance(cache, dict) or not isinstance(cache.get("entries"), dict):
        cache = {
            "schema": CACHE_SCHEMA,
            "created_at_utc": utc_now_iso(),
            "updated_at_utc": utc_now_iso(),
            "embedding_model": os.environ.get(
                "TALOS_RAG_EMBEDDING_MODEL", "BAAI/bge-m3"
            ),
            "store_chunk_counts": {},
            "entries": {},
        }
    cache.setdefault("entries", {})
    cache.setdefault("store_chunk_counts", {})
    cache["schema"] = CACHE_SCHEMA
    return cache


def _serialize_chunk(chunk: Any) -> Dict[str, Any]:
    metadata = dict(getattr(chunk, "metadata", {}) or {})
    return {
        "chunk_id": str(getattr(chunk, "chunk_id", "")),
        "score": float(getattr(chunk, "score", 0.0) or 0.0),
        "text": str(getattr(chunk, "text", "") or ""),
        "sitting_date": str(
            metadata.get("sitting_date")
            or metadata.get("session_date")
            or ""
        ),
        "session_date": str(metadata.get("session_date", "") or ""),
        "source": str(metadata.get("source", "") or ""),
        "speaker_name": str(metadata.get("speaker_name", "") or ""),
    }


def ensure_retrieval_cache(
    tasks: Sequence[Dict[str, Any]],
    *,
    top_k: int,
    cache_path: Path = RETRIEVAL_CACHE_PATH,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Populate the retrieval cache for every (question, twin, top_k)."""
    os.environ.setdefault("TALOS_RAG_EMBEDDING_MODEL", "BAAI/bge-m3")
    cache = load_retrieval_cache(cache_path)
    entries: Dict[str, Any] = cache["entries"]
    missing_by_twin: Dict[str, List[Dict[str, Any]]] = {}
    for task in tasks:
        qid = task["question_id"]
        twin = task["target_twin"]
        query = task["reverse_question"]
        ckey = _retrieval_cache_key(qid, twin, query, top_k)
        entry = entries.get(ckey)
        if entry and entry.get("query") == query and entry.get("chunks") is not None:
            continue
        missing_by_twin.setdefault(twin, []).append(task)

    if not missing_by_twin:
        if verbose:
            print(
                f"[retrieval] cache hit for all {len(tasks)} tasks "
                f"({len(entries)} cached entries)",
                flush=True,
            )
        return cache

    from talos_src.core.rag.settings import RagSettings
    from talos_src.core.rag.vector_store import get_store, reset_stores

    settings = RagSettings.from_env()
    started = time.time()
    total_done = 0
    total_missing = sum(len(v) for v in missing_by_twin.values())
    try:
        for twin in LEADERS:
            group = missing_by_twin.get(twin)
            if not group:
                continue
            agent_id = TWIN_AGENT_IDS[twin]
            store_path = RAG_ROOT / agent_id / "rag" / "qdrant"
            if not store_path.exists():
                raise RuntimeError(f"pre-cutoff RAG store missing: {store_path}")
            store = get_store(store_path)
            try:
                cnt = store.count(agent_id=agent_id)
                cache["store_chunk_counts"][twin] = int(cnt)
            except Exception as exc:  # noqa: BLE001
                cache["store_chunk_counts"][twin] = None
                if verbose:
                    print(f"[retrieval] count failed for {twin}: {exc}", flush=True)
            for i, task in enumerate(group, start=1):
                qid = task["question_id"]
                query = task["reverse_question"]
                ckey = _retrieval_cache_key(qid, twin, query, top_k)
                last_exc: Optional[Exception] = None
                chunks_ser: List[Dict[str, Any]] = []
                for attempt in range(2):
                    try:
                        chunks = store.search(
                            query=query,
                            agent_id=agent_id,
                            top_k=top_k,
                        )
                        chunks_ser = [_serialize_chunk(c) for c in chunks]
                        last_exc = None
                        break
                    except Exception as exc:  # noqa: BLE001
                        last_exc = exc
                        time.sleep(0.5)
                entry: Dict[str, Any] = {
                    "question_id": qid,
                    "target_twin": twin,
                    "agent_id": agent_id,
                    "query": query,
                    "top_k": int(top_k),
                    "store_path": rel_to_project(store_path),
                    "retrieved_at_utc": utc_now_iso(),
                    "chunks": chunks_ser,
                    "max_score": (
                        max((c["score"] for c in chunks_ser), default=0.0)
                        if chunks_ser else 0.0
                    ),
                    "error": (
                        f"{type(last_exc).__name__}: {str(last_exc)[:300]}"
                        if last_exc is not None else None
                    ),
                }
                entries[ckey] = entry
                total_done += 1
                if verbose and (total_done % 10 == 0 or total_done == total_missing):
                    print(
                        f"[retrieval] {total_done}/{total_missing} queries "
                        f"({time.time() - started:.1f}s)",
                        flush=True,
                    )
            cache["updated_at_utc"] = utc_now_iso()
            atomic_write_json(cache_path, cache)
            if verbose:
                print(
                    f"[retrieval] twin {twin}: cached "
                    f"{len(group)} new queries (store chunks={cache['store_chunk_counts'].get(twin)})",
                    flush=True,
                )
    finally:
        try:
            reset_stores()
        except Exception:  # noqa: BLE001
            pass
    cache["updated_at_utc"] = utc_now_iso()
    atomic_write_json(cache_path, cache)
    return cache


def lookup_retrieval(
    cache: Dict[str, Any], task: Dict[str, Any], top_k: int
) -> Optional[Dict[str, Any]]:
    ckey = _retrieval_cache_key(
        task["question_id"],
        task["target_twin"],
        task["reverse_question"],
        top_k,
    )
    entry = cache.get("entries", {}).get(ckey)
    if entry is None:
        return None
    if entry.get("query") != task["reverse_question"]:
        return None
    return entry


def evaluate_gate(
    entry: Optional[Dict[str, Any]], min_score: float
) -> Dict[str, Any]:
    """Apply the retrieval relevance gate to a cached retrieval entry."""
    if entry is None:
        return {
            "status": "missing_cache",
            "max_score": 0.0,
            "retrieved_count": 0,
            "evidence": [],
        }
    if entry.get("error"):
        return {
            "status": "retrieval_error",
            "max_score": 0.0,
            "retrieved_count": len(entry.get("chunks") or []),
            "evidence": [],
            "error": entry.get("error"),
        }
    chunks = list(entry.get("chunks") or [])
    scores = [float(c.get("score", 0.0) or 0.0) for c in chunks]
    max_score = max(scores) if scores else 0.0
    if not chunks:
        return {
            "status": "no_chunks",
            "max_score": 0.0,
            "retrieved_count": 0,
            "evidence": [],
        }
    if max_score < float(min_score) - 1e-12:
        return {
            "status": "below_min_score",
            "max_score": max_score,
            "retrieved_count": len(chunks),
            "evidence": [],
        }
    evidence = [c for c in chunks if float(c.get("score", 0.0) or 0.0) >= float(min_score) - 1e-12]
    if not evidence:
        evidence = [chunks[0]]
    # Deterministic order: highest score first, tie-break chunk_id.
    evidence.sort(key=lambda c: (-float(c.get("score", 0.0) or 0.0), str(c.get("chunk_id", ""))))
    return {
        "status": "pass",
        "max_score": max_score,
        "retrieved_count": len(chunks),
        "evidence": evidence,
    }


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

EVAL_CONTRACT_EL = """---
ΟΔΗΓΙΕΣ ΑΞΙΟΛΟΓΗΣΗΣ (ΨΗΦΙΑΚΟ ΔΙΔΥΜΟ):
- Απαντάς ΜΟΝΟ ως το πρόσωπο που περιγράφεται παραπάνω, με γνώση αποκλειστικά από τα παρεχόμενα αποσπάσματα προ-αποκοπής (πριν από 10/05/2023). Μην χρησιμοποιήσεις γεγονότα μετά την 10/05/2023.
- Για κάθε ερώτηση επέστρεψε ΕΝΑ flat array 5 στοιχείων: [αριθμός_ερώτησης, vote, stance, rationale, rag_labels].
- vote: "YES" (θετική στάση), "NO" (αρνητική στάση), "NEUTRAL" (ουδέτερη στάση), "UNSUPPORTED" (ΜΟΝΟ αν τα παρεχόμενα αποσπάσματα δεν αρκούν).
- stance: αριθμός από -1 έως 1 (YES θετικό π.χ. 0.8, NO αρνητικό π.χ. -0.8, NEUTRAL 0.0). Για UNSUPPORTED: null.
- rationale: πολύ σύντομη φράση στα ελληνικά, 3 έως 7 λέξεις, μόνο από τα αποσπάσματα.
- rag_labels: string με τις ετικέτες C1, C2, ... χωρισμένες με κόμμα (π.χ. "C1,C3") από τα αποσπάσματα που χρησιμοποίησες. Για UNSUPPORTED: "".
- Χρησιμοποίησε ΜΟΝΟ ετικέτες αποσπασμάτων από τα παρεχόμενα. Μην επινοείς.
- Απάντησε ΜΟΝΟ με έγκυρο συμπαγές JSON πίνακα από arrays, χωρίς markdown, χωρίς ονόματα πεδίων:
[[1,"YES",0.8,"Υπέρ της μείωσης φόρων","C1"],[2,"NO",-0.8,"Κατά της αύξησης φόρων","C2,C3"]]
- Μία γραμμή-array για κάθε ερώτηση, με τον αριθμό της ερώτησης (1, 2, ...) στη σειρά που δίνονται."""


def load_persona_text(target_twin: str) -> str:
    agent_id = TWIN_AGENT_IDS[target_twin]
    path = PROMPTS_DIR / f"{agent_id}.prompt.txt"
    if not path.is_file():
        raise RuntimeError(f"persona prompt missing: {path}")
    return path.read_text(encoding="utf-8").strip()


def clean_chunk_text(text: str, max_chars: int) -> str:
    cleaned = re.sub(r"^\[Speaker:[^\]]*\]\s*", "", text.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if max_chars > 0 and len(cleaned) > max_chars:
        cut = cleaned[:max_chars]
        space_idx = cut.rfind(" ")
        if space_idx > int(max_chars * 0.6):
            cut = cut[:space_idx]
        cleaned = cut.rstrip(" ,.;·-–—") + "…"
    return cleaned


def build_evidence_blocks(
    task: Dict[str, Any],
    evidence_chunks: Sequence[Dict[str, Any]],
    chunk_max_chars: int,
) -> Tuple[List[str], Dict[str, str], List[str]]:
    """Format retrieved chunks for one question with compact labels C1..Ck.

    Returns (lines, label_to_chunk_id, actual_chunk_ids).
    """
    lines: List[str] = []
    label_to_id: Dict[str, str] = {}
    actual_ids: List[str] = []
    for idx, chunk in enumerate(evidence_chunks, start=1):
        label = f"C{idx}"
        chunk_id = str(chunk.get("chunk_id", "") or "")
        label_to_id[label] = chunk_id
        actual_ids.append(chunk_id)
        date = str(
            chunk.get("sitting_date")
            or chunk.get("session_date")
            or "χωρίς ημερομηνία"
        )
        score = float(chunk.get("score", 0.0) or 0.0)
        body = clean_chunk_text(str(chunk.get("text", "") or ""), chunk_max_chars)
        lines.append(f"[{label} | ημερομηνία={date} | ομοιότητα={score:.3f}] {body}")
    return lines, label_to_id, actual_ids


def build_batch_messages(
    target_twin: str,
    items: Sequence[Dict[str, Any]],
    *,
    chunk_max_chars: int,
    feedback: str = "",
) -> List[Dict[str, str]]:
    """Build system + user messages for a batch of same-twin questions.

    Each item carries ``task`` and ``evidence`` (gate evidence chunks). Only
    the twin's own pre-cutoff chunks and the reverse question are shown; the
    real politician's stance/evidence is NEVER passed to the twin.
    """
    persona = load_persona_text(target_twin)
    system = persona + "\n\n" + EVAL_CONTRACT_EL
    blocks: List[str] = []
    for idx, item in enumerate(items, start=1):
        task = item["task"]
        lines, _, _ = build_evidence_blocks(
            task, item["evidence"], chunk_max_chars
        )
        block = [
            f"=== ΕΡΩΤΗΣΗ {idx} ===",
            f"Ερώτηση: {task['reverse_question']}",
            "Προ-αποκοπής αποσπάσματα από τον λόγο σου:",
        ]
        block.extend(lines)
        blocks.append("\n".join(block))
    user_parts = [
        "Απάντησε στις παρακάτω ερωτήσεις χρησιμοποιώντας ΜΟΝΟ τα παρεχόμενα προ-αποκοπής αποσπάσματα. "
        "Θυμήσου: μία flat array 5 στοιχείων ανά ερώτηση "
        "[αριθμός, vote, stance, rationale, rag_labels], "
        "rationale 3-7 λέξεις στα ελληνικά, rag_labels μόνο ετικέτες C1, C2, ... χωρισμένες με κόμμα. "
        "Επίστρεψε ΜΟΝΟ τον συμπαγή πίνακα JSON.",
        "",
        "\n\n".join(blocks),
    ]
    if feedback:
        user_parts.extend(["", feedback])
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


# ---------------------------------------------------------------------------
# JSON extraction and strict validation
# ---------------------------------------------------------------------------


def strip_think_and_fences(text: str) -> str:
    t = str(text or "")
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"<\|[^>]*\|>", "", t)
    t = t.strip().lstrip("\ufeff")
    # Remove surrounding or embedded markdown fences.
    t = re.sub(r"```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = t.replace("```", "")
    return t.strip()


def extract_json_payload(text: str) -> Tuple[Optional[Any], Optional[str]]:
    """Extract the first valid JSON object/array from model output."""
    cleaned = strip_think_and_fences(text)
    if not cleaned:
        return None, "empty model output"
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, (dict, list)):
            return obj, None
    except Exception:  # noqa: BLE001
        pass
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch not in "{[":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned[idx:])
            if isinstance(obj, (dict, list)):
                return obj, None
        except Exception:  # noqa: BLE001
            continue
    return None, "no valid JSON object/array found in model output"


Mapping_like = Dict[str, str]


def _resolve_rag_reference(
    ref: Any, label_to_id: Dict[str, str], id_to_label: Dict[str, str]
) -> Tuple[Optional[str], Optional[str]]:
    if not isinstance(ref, str):
        return None, f"rag_id must be string, got {type(ref).__name__}"
    token = ref.strip()
    if not token:
        return None, "empty rag_id"
    if token in label_to_id:
        return label_to_id[token], None
    upper = token.upper()
    if upper in label_to_id:
        return label_to_id[upper], None
    if token in id_to_label:
        return token, None
    return None, f"unknown rag_id {token!r} (not among provided chunks)"


def validate_answer(
    raw: Any,
    expected_qid: str,
    label_to_id: Dict[str, str],
    provided_ids: Sequence[str],
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], List[str]]:
    """Strictly validate one model answer.

    Returns ``(normalized, repairable, errors)``.
    - ``normalized``: fully valid answer dict with keys vote/stance/rationale/
      rag_ids (actual chunk ids).
    - ``repairable``: answer whose only defect is NEUTRAL with ``stance=null``
      (normalized later to 0.0 with a provenance note).
    - ``errors``: list of human-readable validation errors.
    """
    errors: List[str] = []
    if not isinstance(raw, dict):
        return None, None, ["answer is not a JSON object"]

    # question_id (strictly required and must match)
    raw_qid = raw.get("question_id")
    if not isinstance(raw_qid, str) or raw_qid.strip() != expected_qid:
        errors.append(
            f"question_id {raw_qid!r} does not match expected {expected_qid!r}"
        )

    # vote
    raw_vote = raw.get("vote")
    vote: Optional[str] = None
    if not isinstance(raw_vote, str):
        errors.append("vote must be a string")
    else:
        vote = raw_vote.strip().upper()
        if vote not in VOTES:
            errors.append(
                f"vote {raw_vote!r} invalid (must be YES|NO|NEUTRAL|UNSUPPORTED)"
            )
            vote = None

    # rationale
    rationale_raw = raw.get("rationale")
    rationale = ""
    if not isinstance(rationale_raw, str) or not rationale_raw.strip():
        errors.append("rationale must be a non-empty string")
    else:
        rationale = rationale_raw.strip()
        if len(rationale) > 600:
            errors.append("rationale too long (>600 chars)")
        if _FOREIGN_SCRIPT_RE.search(rationale):
            errors.append("rationale contains non-Greek/Latin script characters")

    # stance
    stance_present = "stance" in raw
    stance_raw = raw.get("stance")
    stance: Optional[float] = None
    repairable_neutral_null = False
    if vote == "UNSUPPORTED":
        if not stance_present or stance_raw is not None:
            errors.append("UNSUPPORTED requires stance=null")
    elif vote in ("YES", "NO", "NEUTRAL"):
        if stance_raw is None:
            if vote == "NEUTRAL":
                repairable_neutral_null = True
                errors.append("NEUTRAL requires numeric stance 0.0 (got null)")
            else:
                errors.append(f"{vote} requires numeric stance (got null)")
        elif isinstance(stance_raw, bool) or not isinstance(
            stance_raw, (int, float)
        ):
            errors.append(
                f"stance must be a number, got {type(stance_raw).__name__}"
            )
        else:
            stance_val = float(stance_raw)
            if not math.isfinite(stance_val):
                errors.append("stance must be finite")
            elif stance_val < -1.0 or stance_val > 1.0:
                errors.append(f"stance {stance_val} outside [-1, 1]")
            elif vote == "YES" and not stance_val > 0.0:
                errors.append("YES requires positive stance (> 0)")
            elif vote == "NO" and not stance_val < 0.0:
                errors.append("NO requires negative stance (< 0)")
            elif vote == "NEUTRAL" and abs(stance_val) > 1e-9:
                errors.append("NEUTRAL requires stance 0.0")
            else:
                stance = stance_val

    # rag_ids
    raw_rag = raw.get("rag_ids")
    rag_ids: List[str] = []
    if not isinstance(raw_rag, list):
        errors.append("rag_ids must be a list")
    else:
        if vote == "UNSUPPORTED":
            # Normalize: UNSUPPORTED rows always carry [] regardless of
            # what extra ids the model may have echoed.
            rag_ids = []
        else:
            id_to_label = {cid: lbl for lbl, cid in label_to_id.items()}
            provided_set = set(provided_ids)
            seen_ids = set()
            for ref in raw_rag:
                resolved, err = _resolve_rag_reference(ref, label_to_id, id_to_label)
                if err:
                    errors.append(err)
                    continue
                assert resolved is not None
                if resolved not in provided_set:
                    errors.append(f"rag_id {ref!r} is not a provided chunk")
                    continue
                if resolved not in seen_ids:
                    seen_ids.add(resolved)
                    rag_ids.append(resolved)
            if vote in ("YES", "NO", "NEUTRAL") and not raw_rag:
                errors.append("rag_ids must cite at least one provided chunk")
            elif not rag_ids and not errors:
                errors.append("rag_ids must cite at least one provided chunk")

    if errors:
        if repairable_neutral_null and vote == "NEUTRAL" and len(errors) == 1:
            repairable = {
                "vote": "NEUTRAL",
                "stance": 0.0,
                "rationale": rationale,
                "rag_ids": rag_ids,
                "_neutral_null_normalized": True,
            }
            return None, repairable, errors
        return None, None, errors

    assert vote is not None
    if vote == "UNSUPPORTED":
        stance_final: Optional[float] = None
        rag_final = []
    else:
        stance_final = float(stance) if stance is not None else 0.0
        rag_final = list(rag_ids)
    return {
        "vote": vote,
        "stance": stance_final,
        "rationale": rationale,
        "rag_ids": rag_final,
    }, None, []


def _parse_rag_labels_field(raw_labels: Any) -> Any:
    """Accept either a list of labels or a comma/space separated string."""
    if isinstance(raw_labels, list):
        return raw_labels
    if isinstance(raw_labels, str):
        text = raw_labels.strip()
        if not text:
            return []
        # Defensive: tolerate whitespace or brackets around the label list.
        text = text.strip("[]")
        return [tok for tok in re.split(r"[,;\s]+", text) if tok]
    return raw_labels


def _compact_row_to_raw(
    entry: Sequence[Any], expected_qids: Sequence[str]
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Convert a compact model row [index, vote, stance, rationale, labels]."""
    if len(entry) != 5:
        return None, f"compact answer row must have 5 elements, got {len(entry)}"
    ident, vote, stance, rationale, rag_labels = entry
    qid: Optional[str] = None
    if isinstance(ident, bool):
        return None, f"invalid question index {ident!r}"
    if isinstance(ident, int):
        idx = ident
    elif isinstance(ident, str) and ident.strip().isdigit():
        idx = int(ident.strip())
    elif isinstance(ident, str) and ident.strip() in expected_qids:
        qid = ident.strip()
        idx = 0
    else:
        return None, f"invalid question index/reference {ident!r}"
    if qid is None:
        if idx < 1 or idx > len(expected_qids):
            return None, (
                f"question index {idx} out of range 1..{len(expected_qids)}"
            )
        qid = expected_qids[idx - 1]
    return {
        "question_id": qid,
        "vote": vote,
        "stance": stance,
        "rationale": rationale,
        "rag_ids": _parse_rag_labels_field(rag_labels),
    }, None


def parse_model_payload(
    text: str,
    expected_qids: Sequence[str],
    item_label_maps: Dict[str, Dict[str, str]],
    item_provided_ids: Dict[str, Sequence[str]],
) -> Dict[str, Any]:
    """Parse and validate a model response for one or more expected qids.

    Supports the compact array-of-rows format used by the twin prompt
    (``[[index, vote, stance, rationale, "C1,C2"], ...]``) and, for
    robustness/backward compatibility, object payloads with
    ``question_id/vote/stance/rationale/rag_ids``.

    Returns dict with:
      - ``valid``: qid -> normalized answer
      - ``repairable``: qid -> repairable answer (NEUTRAL null only)
      - ``errors``: list of strings
      - ``parse_error``: optional string when no usable JSON payload
      - ``missing``: qids not present in payload
    """
    result: Dict[str, Any] = {
        "valid": {},
        "repairable": {},
        "errors": [],
        "missing": [],
        "parse_error": None,
        "raw_payload_type": None,
    }
    payload, err = extract_json_payload(text)
    if err is not None:
        result["parse_error"] = err
        result["missing"] = list(expected_qids)
        return result

    answers_list: Optional[List[Any]] = None
    if isinstance(payload, dict):
        result["raw_payload_type"] = "object"
        if isinstance(payload.get("answers"), list):
            answers_list = payload["answers"]
        elif "vote" in payload or "question_id" in payload:
            answers_list = [payload]
        else:
            # Support a mapping {qid: answer_dict} as a defensive fallback.
            if payload and all(
                isinstance(v, dict) and k in expected_qids
                for k, v in payload.items()
            ):
                answers_list = []
                for k, v in payload.items():
                    vv = dict(v)
                    vv.setdefault("question_id", k)
                    answers_list.append(vv)
    elif isinstance(payload, list):
        result["raw_payload_type"] = "array"
        if (
            len(payload) == 5
            and not isinstance(payload[0], (list, dict, bool))
            and isinstance(payload[1], str)
            and payload[1].strip().upper() in VOTES
        ):
            # Single-answer flat row without the outer array wrapper.
            answers_list = [payload]
        else:
            answers_list = payload

    if answers_list is None:
        result["parse_error"] = (
            "JSON payload does not match expected schema: compact rows "
            "[[index, vote, stance, rationale, \"C1,C2\"], ...]"
        )
        result["missing"] = list(expected_qids)
        return result

    expected_set = set(expected_qids)
    by_qid: Dict[str, List[Any]] = {}
    unprefixed: List[Any] = []
    extra_qids: List[str] = []
    for entry in answers_list:
        if isinstance(entry, (list, tuple)):
            raw_entry, compact_err = _compact_row_to_raw(entry, expected_qids)
            if compact_err is not None or raw_entry is None:
                result["errors"].append(compact_err or "invalid compact row")
                continue
            qid_norm = str(raw_entry["question_id"])
            by_qid.setdefault(qid_norm, []).append(raw_entry)
            continue
        if not isinstance(entry, dict):
            result["errors"].append(
                "answer entry must be an object or a 5-element array"
            )
            continue
        qid = entry.get("question_id")
        if isinstance(qid, str) and qid.strip():
            qid_norm = qid.strip()
            if qid_norm in expected_set:
                by_qid.setdefault(qid_norm, []).append(entry)
            else:
                extra_qids.append(qid_norm)
        else:
            unprefixed.append(entry)
    # Single-question convenience: tolerate one answer without question_id by
    # assigning it to the only expected qid (still flagged if content invalid).
    if len(expected_qids) == 1 and not by_qid and len(unprefixed) == 1:
        entry = dict(unprefixed[0])
        entry["question_id"] = expected_qids[0]
        by_qid[expected_qids[0]] = [entry]
        unprefixed = []
    for entry in unprefixed:
        result["errors"].append("answer missing question_id")
    if extra_qids:
        result["errors"].append(
            f"unexpected question_id(s): {', '.join(extra_qids[:5])}"
        )

    for qid in expected_qids:
        entries = by_qid.get(qid) or []
        if not entries:
            result["missing"].append(qid)
            continue
        if len(entries) > 1:
            result["errors"].append(f"{qid}: duplicate answers for question_id")
            continue
        norm, repairable, errs = validate_answer(
            entries[0],
            qid,
            item_label_maps.get(qid, {}),
            item_provided_ids.get(qid, []),
        )
        if norm is not None:
            result["valid"][qid] = norm
        elif repairable is not None:
            result["repairable"][qid] = repairable
            for e in errs:
                result["errors"].append(f"{qid}: {e}")
        else:
            for e in errs:
                result["errors"].append(f"{qid}: {e}")
    for qid in result["missing"]:
        result["errors"].append(f"{qid}: missing answer in model output")
    return result


# ---------------------------------------------------------------------------
# Row builders and row validation
# ---------------------------------------------------------------------------


def make_base_row(task: Dict[str, Any], max_score: float) -> Dict[str, Any]:
    return {
        "question_id": task["question_id"],
        "source_leader": task["source_leader"],
        "target_twin": task["target_twin"],
        "theme": task["theme"],
        "vote": "UNSUPPORTED",
        "stance": None,
        "rationale": "",
        "rag_ids": [],
        "retrieval_max_score": round(float(max_score), 6),
        "mode": task["mode"],
        "retrieval_query": task["reverse_question"],
        "retrieved_count": 0,
        "attempts": 0,
        "model": None,
        "timestamp_utc": utc_now_iso(),
    }


def make_gated_unsupported_row(
    task: Dict[str, Any], gate: Dict[str, Any]
) -> Dict[str, Any]:
    row = make_base_row(task, float(gate.get("max_score", 0.0) or 0.0))
    status = gate.get("status", "no_chunks")
    if status == "below_min_score":
        rationale = GATED_RATIONALE_BELOW_SCORE
        reason = "below_min_score"
    elif status == "retrieval_error":
        rationale = RETRIEVAL_ERROR_RATIONALE
        reason = "retrieval_error"
    elif status == "no_chunks":
        rationale = GATED_RATIONALE_NO_CHUNKS
        reason = "no_retrieved_chunks"
    else:
        rationale = GATED_RATIONALE_NO_CHUNKS
        reason = status
    row.update({
        "rationale": rationale,
        "retrieved_count": int(gate.get("retrieved_count", 0) or 0),
        "attempts": 0,
        "unsupported_reason": reason,
    })
    if gate.get("error"):
        row["retrieval_error"] = str(gate["error"])[:300]
    return row


def make_invalid_output_row(
    task: Dict[str, Any],
    max_score: float,
    retrieved_count: int,
    attempts: int,
    model_id: Optional[str],
    *,
    reason: str,
    rationale: Optional[str] = None,
    errors: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    row = make_base_row(task, max_score)
    row.update({
        "rationale": rationale or INVALID_OUTPUT_RATIONALE,
        "retrieved_count": int(retrieved_count),
        "attempts": int(attempts),
        "model": model_id,
        "unsupported_reason": reason,
    })
    if errors:
        row["validation_errors"] = [str(e)[:200] for e in list(errors)[:5]]
    return row


def make_supported_row(
    task: Dict[str, Any],
    answer: Dict[str, Any],
    max_score: float,
    retrieved_count: int,
    attempts: int,
    model_id: Optional[str],
    *,
    normalized_neutral_null: bool = False,
) -> Dict[str, Any]:
    vote = answer["vote"]
    row = make_base_row(task, max_score)
    row.update({
        "vote": vote,
        "stance": None if vote == "UNSUPPORTED" else float(answer["stance"]),
        "rationale": answer["rationale"],
        "rag_ids": [] if vote == "UNSUPPORTED" else list(answer["rag_ids"]),
        "retrieved_count": int(retrieved_count),
        "attempts": int(attempts),
        "model": model_id,
    })
    if vote == "UNSUPPORTED":
        row["unsupported_reason"] = "model_unsupported"
    if normalized_neutral_null:
        row["stance_normalized_from_null"] = True
    return row


def validate_row_schema(
    row: Any,
    extracted_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    retrieval_index: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
) -> List[str]:
    """Validate one final output row against the strict contract."""
    errors: List[str] = []
    if not isinstance(row, dict):
        return ["row is not an object"]
    for field in REQUIRED_ROW_FIELDS:
        if field not in row:
            errors.append(f"missing required field {field}")
    if errors:
        return errors
    qid = row.get("question_id")
    if not isinstance(qid, str) or not qid.strip():
        errors.append("question_id must be non-empty string")
    mode = row.get("mode", "self_only")
    if mode not in MODES:
        errors.append(f"mode invalid: {mode!r}")
    source_leader = row.get("source_leader")
    target_twin = row.get("target_twin")
    if source_leader not in LEADERS:
        errors.append(f"source_leader invalid: {source_leader!r}")
    if target_twin not in LEADERS:
        errors.append(f"target_twin invalid: {target_twin!r}")
    theme = row.get("theme")
    if theme not in THEMES:
        errors.append(f"theme invalid: {theme!r}")
    if extracted_by_id is not None and isinstance(qid, str) and qid in extracted_by_id:
        src = extracted_by_id[qid]
        if source_leader != src["source_leader"]:
            errors.append("source_leader does not match extracted row")
        if theme != src["theme"]:
            errors.append("theme does not match extracted row")
        if "retrieval_query" in row and row["retrieval_query"] != src["reverse_question"]:
            errors.append("retrieval_query does not preserve reverse_question verbatim")
    elif extracted_by_id is not None:
        errors.append(f"unknown question_id {qid!r}")
    if mode == "self_only" and target_twin != source_leader:
        errors.append("self_only row must target its own source_leader")
    vote = row.get("vote")
    if vote not in VOTES:
        errors.append(f"vote invalid: {vote!r}")
    stance = row.get("stance")
    if vote == "UNSUPPORTED":
        if stance is not None:
            errors.append("UNSUPPORTED requires stance null")
    else:
        if isinstance(stance, bool) or not isinstance(stance, (int, float)):
            errors.append("supported vote requires numeric stance")
        else:
            sval = float(stance)
            if not math.isfinite(sval):
                errors.append("stance must be finite")
            elif sval < -1.0 or sval > 1.0:
                errors.append("stance outside [-1, 1]")
            elif vote == "YES" and not sval > 0:
                errors.append("YES stance must be > 0")
            elif vote == "NO" and not sval < 0:
                errors.append("NO stance must be < 0")
            elif vote == "NEUTRAL" and abs(sval) > 1e-9:
                errors.append("NEUTRAL stance must be 0.0")
    rationale = row.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        errors.append("rationale must be non-empty string")
    elif _FOREIGN_SCRIPT_RE.search(rationale):
        errors.append("rationale contains foreign-script characters")
    rag_ids = row.get("rag_ids")
    if not isinstance(rag_ids, list) or not all(
        isinstance(x, str) and x.strip() for x in rag_ids
    ):
        errors.append("rag_ids must be a list of non-empty strings")
    else:
        if len(set(rag_ids)) != len(rag_ids):
            errors.append("rag_ids contains duplicates")
        if vote == "UNSUPPORTED":
            if rag_ids:
                errors.append("UNSUPPORTED requires rag_ids []")
        else:
            if not rag_ids:
                errors.append("supported vote requires non-empty rag_ids")
            if retrieval_index is not None and isinstance(qid, str):
                entry = retrieval_index.get((qid, str(target_twin)))
                if entry is not None:
                    allowed = {
                        str(c.get("chunk_id"))
                        for c in (entry.get("chunks") or [])
                    }
                    for rid in rag_ids:
                        if rid not in allowed:
                            errors.append(f"rag_id {rid!r} not among retrieved chunks")
    rms = row.get("retrieval_max_score")
    if isinstance(rms, bool) or not isinstance(rms, (int, float)):
        errors.append("retrieval_max_score must be numeric")
    elif not math.isfinite(float(rms)) or float(rms) < 0.0 or float(rms) > 1.000001:
        errors.append("retrieval_max_score out of range [0,1]")
    if isinstance(qid, str) and mode == "full_matrix" and target_twin == source_leader:
        pass  # own-leader cell is valid in full_matrix
    return errors


def build_retrieval_index(
    cache: Dict[str, Any], rows: Sequence[Dict[str, Any]], top_k: int
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Map (question_id, target_twin) -> cached retrieval entry."""
    index: Dict[Tuple[str, str], Dict[str, Any]] = {}
    entries = cache.get("entries", {})
    for row in rows:
        qid = row.get("question_id")
        twin = row.get("target_twin")
        query = row.get("retrieval_query")
        if not (isinstance(qid, str) and isinstance(twin, str) and isinstance(query, str)):
            continue
        ckey = _retrieval_cache_key(qid, twin, query, top_k)
        entry = entries.get(ckey)
        if entry is not None:
            index[(qid, twin)] = entry
    return index


# ---------------------------------------------------------------------------
# Checkpoint state and recovery
# ---------------------------------------------------------------------------


def default_state() -> Dict[str, Any]:
    now = utc_now_iso()
    return {
        "schema": STATE_SCHEMA,
        "created_at_utc": now,
        "updated_at_utc": now,
        "completed": {},
        "modes": {},
        "run_stats": {
            "llm_requests": 0,
            "llm_successes": 0,
            "llm_errors": 0,
            "validation_retries": 0,
            "single_item_fallbacks": 0,
            "batches_completed": 0,
            "invalid_output_rows": 0,
            "model_unsupported_rows": 0,
            "retrieval_gate_rows": 0,
            "retrieval_error_rows": 0,
            "errors": [],
        },
    }


def load_state(path: Path = STATE_PATH) -> Dict[str, Any]:
    state = load_json(path)
    if not isinstance(state, dict):
        state = default_state()
    base = default_state()
    for key, value in base.items():
        state.setdefault(key, value)
    if not isinstance(state.get("completed"), dict):
        state["completed"] = {}
    if not isinstance(state.get("modes"), dict):
        state["modes"] = {}
    stats = state.setdefault("run_stats", {})
    for key, value in base["run_stats"].items():
        stats.setdefault(key, value if not isinstance(value, list) else [])
    return state


def save_state(state: Dict[str, Any], path: Path = STATE_PATH) -> None:
    state["schema"] = STATE_SCHEMA
    state["updated_at_utc"] = utc_now_iso()
    atomic_write_json(path, state)


def recover_from_batch_files(
    state: Dict[str, Any], batch_dir: Path = BATCH_DIR
) -> int:
    """Merge valid per-batch rows into state (crash recovery)."""
    recovered = 0
    if not batch_dir.is_dir():
        return 0
    completed = state.setdefault("completed", {})
    for path in sorted(batch_dir.glob("*.json")):
        payload = load_json(path)
        if not isinstance(payload, dict):
            continue
        results = payload.get("results")
        if not isinstance(results, list):
            continue
        for row in results:
            if validate_row_schema(row):
                continue
            mode = row.get("mode", "self_only")
            key = key_for(mode, str(row["question_id"]), str(row["target_twin"]))
            if key in completed:
                continue
            completed[key] = {
                "key": key,
                "mode": mode,
                "question_id": row["question_id"],
                "target_twin": row["target_twin"],
                "batch_file": rel_to_project(path),
                "completed_at_utc": row.get("timestamp_utc") or utc_now_iso(),
                "row": row,
            }
            recovered += 1
    return recovered


def recover_from_existing_votes(state: Dict[str, Any], votes_path: Path = VOTES_PATH) -> int:
    """Import valid rows from an existing twin_votes.jsonl if state is empty."""
    if state.get("completed"):
        return 0
    if not votes_path.is_file():
        return 0
    recovered = 0
    try:
        rows = load_jsonl(votes_path)
    except Exception:  # noqa: BLE001
        return 0
    completed = state.setdefault("completed", {})
    for row in rows:
        if validate_row_schema(row):
            continue
        mode = row.get("mode", "self_only")
        key = key_for(mode, str(row["question_id"]), str(row["target_twin"]))
        completed[key] = {
            "key": key,
            "mode": mode,
            "question_id": row["question_id"],
            "target_twin": row["target_twin"],
            "batch_file": None,
            "completed_at_utc": row.get("timestamp_utc") or utc_now_iso(),
            "row": row,
        }
        recovered += 1
    return recovered


def rows_from_state(
    state: Dict[str, Any],
    extracted_rows: Sequence[Dict[str, Any]],
    modes: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    order = {str(r["question_id"]): idx for idx, r in enumerate(extracted_rows)}
    leader_order = {name: idx for idx, name in enumerate(LEADERS)}
    mode_order = {name: idx for idx, name in enumerate(MODES)}
    rows: List[Dict[str, Any]] = []
    for entry in state.get("completed", {}).values():
        row = entry.get("row") if isinstance(entry, dict) else None
        if not isinstance(row, dict):
            continue
        row_mode = row.get("mode", "self_only")
        if modes is not None and row_mode not in modes:
            continue
        if validate_row_schema(row):
            continue
        rows.append(row)
    rows.sort(key=lambda r: (
        mode_order.get(r.get("mode", "self_only"), 99),
        order.get(str(r.get("question_id")), 10**9),
        leader_order.get(str(r.get("target_twin")), 99),
    ))
    return rows


def write_merged_votes(
    state: Dict[str, Any],
    extracted_rows: Sequence[Dict[str, Any]],
    path: Path = VOTES_PATH,
) -> List[Dict[str, Any]]:
    rows = rows_from_state(state, extracted_rows)
    atomic_write_jsonl(path, rows)
    return rows


def merge_run_stats(state: Dict[str, Any], increments: Dict[str, Any]) -> None:
    stats = state.setdefault("run_stats", {})
    for key, value in increments.items():
        if key == "errors":
            errors = stats.setdefault("errors", [])
            if isinstance(value, list):
                errors.extend(value)
                if len(errors) > 200:
                    del errors[:-200]
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            stats[key] = int(stats.get(key, 0) or 0) + int(value)


# ---------------------------------------------------------------------------
# LLM backend
# ---------------------------------------------------------------------------


def build_backend(
    profile: str, model: str, timeout: float
) -> Tuple[Any, Dict[str, Any]]:
    """Resolve a local-only OpenAI-compatible backend via endpoints.py."""
    os.environ.setdefault("TALOS_RAG_EMBEDDING_MODEL", "BAAI/bge-m3")
    from answer_reframing_pipeline import ensure_talos_src

    ensure_talos_src()
    from talos_src import paths

    paths.bind_engine_paths()
    from answer_reframing_pipeline.endpoints import (
        is_local_llm_endpoint,
        resolve_lab_backend,
    )
    from talos_src.core.plurals_runtime import OpenAICompatibleBackend

    model_id = model or DEFAULT_MODELS.get(profile, "")
    base, info = resolve_lab_backend(profile, model_id)
    base_url = str(info.get("base_url") or getattr(base, "base_url", ""))
    if not is_local_llm_endpoint(base_url):
        raise RuntimeError(f"refusing non-local endpoint: {base_url}")
    backend = OpenAICompatibleBackend(
        model=str(info.get("served_model") or base.model),
        base_url=base_url,
        api_key=str(getattr(base, "api_key", "") or "local-no-key"),
        timeout=float(timeout),
        max_retries=1,
        enable_thinking=False,
    )
    info = dict(info)
    info["timeout_s"] = float(timeout)
    info["network_policy"] = "local-vllm-only"
    return backend, info


# ---------------------------------------------------------------------------
# Batch execution
# ---------------------------------------------------------------------------


def _feedback_text(errors: Sequence[str], raw_text: str = "") -> str:
    err_text = "; ".join(str(e) for e in list(errors)[:8])
    if len(err_text) > 900:
        err_text = err_text[:900] + "…"
    lines = [
        "Η προηγούμενη απάντησή σου ήταν άκυρη.",
        f"Σφάλματα: {err_text}",
        "Διόρθωσε και επίστρεψε ΞΑΝΑ ΜΟΝΟ τον έγκυρο συμπαγή πίνακα JSON "
        "[[αριθμός, \"YES|NO|NEUTRAL|UNSUPPORTED\", stance, \"rationale\", \"C1,C2\"], ...] "
        "για όλες τις ερωτήσεις, με ΜΟΝΟ ετικέτες C1, C2, ... στο rag_labels.",
    ]
    return "\n".join(lines)


def _max_tokens_for(n_items: int) -> int:
    # Tight cap to keep decode time bounded on the slow shared endpoint.
    # Compact answer ~25-35 tokens (index, vote, stance, short Greek rationale,
    # comma-separated C-labels) plus wrapper allowance.
    return max(120, min(900, 45 * n_items + 55))


def call_and_validate_batch(
    batch_items: Sequence[Dict[str, Any]],
    *,
    backend: Any,
    model_id: str,
    chunk_max_chars: int,
    max_retries: int,
    temperature: float,
    seed: int,
) -> Dict[str, Any]:
    """Call the LLM for a batch (same twin) with validation retries.

    Returns dict with rows finalized only up to validated content? No — this
    returns per-item outcomes:
      {"outcomes": {qid: {"status": "valid"|"repairable"|"invalid"|"missing",
                          "answer":..., "errors":[...], "attempts": n}},
       "stats": {...}, "errors": [...]}
    The caller may fall back to single-item calls for non-valid outcomes.
    """
    target_twin = batch_items[0]["task"]["target_twin"]
    tasks = [item["task"] for item in batch_items]
    expected_qids = [t["question_id"] for t in tasks]
    label_maps: Dict[str, Dict[str, str]] = {}
    provided_ids: Dict[str, List[str]] = {}
    for item in batch_items:
        qid = item["task"]["question_id"]
        _, label_map, actual_ids = build_evidence_blocks(
            item["task"], item["evidence"], chunk_max_chars
        )
        label_maps[qid] = label_map
        provided_ids[qid] = actual_ids

    remaining: List[Dict[str, Any]] = list(batch_items)
    outcomes: Dict[str, Dict[str, Any]] = {}
    repairable_by_qid: Dict[str, Dict[str, Any]] = {}
    attempts_used: Dict[str, int] = {qid: 0 for qid in expected_qids}
    call_errors: List[str] = []
    retry_feedback: List[str] = []
    transport_failed = False
    cur_max_tokens = _max_tokens_for(len(batch_items))
    feedback = ""

    attempts_total = 0
    for attempt_idx in range(1 + max_retries):
        if not remaining:
            break
        remaining_qids = [it["task"]["question_id"] for it in remaining]
        messages = build_batch_messages(
            target_twin,
            remaining,
            chunk_max_chars=chunk_max_chars,
            feedback=feedback,
        )
        attempts_total += 1
        for qid in remaining_qids:
            attempts_used[qid] += 1
        try:
            res = backend.complete(
                model=model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=cur_max_tokens,
                seed=seed,
            )
            raw_text = str(getattr(res, "content", "") or "")
            finish_reason = str(getattr(res, "finish_reason", "") or "")
        except Exception as exc:  # noqa: BLE001
            err_msg = f"{type(exc).__name__}: {str(exc)[:250]}"
            call_errors.append(err_msg)
            transport_failed = True
            feedback = (
                "Η προηγούμενη κλήση απέτυχε τεχνικά. Επίστρεψε ΜΟΝΟ το έγκυρο "
                "συμπαγές JSON {\"answers\":[...]}."
            )
            if attempt_idx < max_retries:
                time.sleep(2.0)
                continue
            break

        parsed = parse_model_payload(
            raw_text,
            remaining_qids,
            {qid: label_maps[qid] for qid in expected_qids},
            {qid: provided_ids[qid] for qid in expected_qids},
        )
        new_remaining: List[Dict[str, Any]] = []
        for qid in remaining_qids:
            if qid in parsed["valid"]:
                outcomes[qid] = {
                    "status": "valid",
                    "answer": parsed["valid"][qid],
                    "attempts": attempts_used[qid],
                    "errors": [],
                }
            elif qid in parsed["repairable"]:
                repairable_by_qid[qid] = {
                    "answer": parsed["repairable"][qid],
                    "attempts": attempts_used[qid],
                }
                new_remaining.append(next(it for it in remaining if it["task"]["question_id"] == qid))
            else:
                new_remaining.append(next(it for it in remaining if it["task"]["question_id"] == qid))
        if not new_remaining:
            remaining = []
            break
        remaining = new_remaining
        # Deterministically upgrade token budget when truncated.
        if finish_reason == "length":
            cur_max_tokens = min(1100, int(cur_max_tokens * 1.5) + 40)
        if parsed["errors"]:
            retry_feedback.append("; ".join(str(e) for e in parsed["errors"][:6])[:500])
        feedback = _feedback_text(parsed["errors"], raw_text)
        if attempt_idx < max_retries:
            continue

    stats = {
        "llm_requests": attempts_total,
        "validation_retries": max(0, attempts_total - 1) if batch_items else 0,
        "llm_errors": len(call_errors),
        "transport_failed": transport_failed,
    }
    if transport_failed:
        # If every call failed, report transport failure; otherwise outcomes
        # already collected remain.
        stats["llm_successes"] = attempts_total - len(call_errors)
    else:
        stats["llm_successes"] = attempts_total

    for qid in expected_qids:
        if qid in outcomes:
            continue
        if qid in repairable_by_qid:
            outcomes[qid] = {
                "status": "repairable",
                "answer": repairable_by_qid[qid]["answer"],
                "attempts": attempts_used[qid],
                "errors": ["NEUTRAL stance null normalized to 0.0"],
            }
            continue
        outcomes[qid] = {
            "status": "missing" if transport_failed else "invalid",
            "answer": None,
            "attempts": attempts_used[qid],
            "errors": call_errors[-2:] if call_errors else ["invalid model output after retries"],
        }
    stats["validation_retry_feedback_count"] = len(retry_feedback)
    return {
        "outcomes": outcomes,
        "stats": stats,
        "errors": call_errors,
        "validation_feedback": retry_feedback,
        "transport_failed": transport_failed,
    }


def finalize_outcome_rows(
    batch_items: Sequence[Dict[str, Any]],
    outcomes: Dict[str, Dict[str, Any]],
    *,
    max_retries: int,
    model_id: str,
    chunk_max_chars: int,
    batch_size: int,
    backend: Any = None,
    temperature: float = 0.0,
    seed: int = 42,
    allow_single_fallback: bool = True,
    runner: Any = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[str], List[Dict[str, Any]]]:
    """Turn batch outcomes into final rows; optional single-question fallback.

    Returns (rows, stats, error_messages, extra_batch_records).
    """
    rows: List[Dict[str, Any]] = []
    stats = {
        "llm_requests": 0,
        "llm_successes": 0,
        "llm_errors": 0,
        "validation_retries": 0,
        "single_item_fallbacks": 0,
        "invalid_output_rows": 0,
        "model_unsupported_rows": 0,
    }
    errors: List[str] = []
    fallback_batches: List[Dict[str, Any]] = []

    fallback_items: List[Dict[str, Any]] = []
    for item in batch_items:
        task = item["task"]
        qid = task["question_id"]
        outcome = outcomes.get(qid)
        max_score = float(item["gate"]["max_score"])
        retrieved_count = int(item["gate"]["retrieved_count"])
        if outcome and outcome["status"] == "valid":
            answer = outcome["answer"]
            row = make_supported_row(
                task, answer, max_score, retrieved_count,
                outcome["attempts"], model_id,
            )
            if answer["vote"] == "UNSUPPORTED":
                stats["model_unsupported_rows"] += 1
            rows.append(row)
        elif outcome and outcome["status"] == "repairable":
            answer = dict(outcome["answer"])
            answer.pop("_neutral_null_normalized", None)
            row = make_supported_row(
                task, answer, max_score, retrieved_count,
                outcome["attempts"], model_id,
                normalized_neutral_null=True,
            )
            rows.append(row)
        else:
            fallback_items.append(item)

    if fallback_items and allow_single_fallback and batch_size > 1 and runner is not None:
        # Fall back to single-question calls for items unresolved by batch.
        for item in fallback_items:
            stats["single_item_fallbacks"] += 1
            single_outcome = runner(item)
            stats["llm_requests"] += single_outcome["stats"].get("llm_requests", 0)
            stats["llm_successes"] += single_outcome["stats"].get("llm_successes", 0)
            stats["llm_errors"] += single_outcome["stats"].get("llm_errors", 0)
            stats["validation_retries"] += single_outcome["stats"].get("validation_retries", 0)
            errors.extend(single_outcome.get("errors", []))
            task = item["task"]
            qid = task["question_id"]
            max_score = float(item["gate"]["max_score"])
            retrieved_count = int(item["gate"]["retrieved_count"])
            out = single_outcome["outcomes"].get(qid)
            if out and out["status"] == "valid":
                answer = out["answer"]
                row = make_supported_row(
                    task, answer, max_score, retrieved_count,
                    out["attempts"], model_id,
                )
                if answer["vote"] == "UNSUPPORTED":
                    stats["model_unsupported_rows"] += 1
                rows.append(row)
            elif out and out["status"] == "repairable":
                answer = dict(out["answer"])
                answer.pop("_neutral_null_normalized", None)
                row = make_supported_row(
                    task, answer, max_score, retrieved_count,
                    out["attempts"], model_id,
                    normalized_neutral_null=True,
                )
                rows.append(row)
            else:
                reason = (
                    "model_call_failed"
                    if (out and out["status"] == "missing") else
                    "invalid_model_output_after_retries"
                )
                rationale = (
                    MODEL_CALL_FAILED_RATIONALE
                    if reason == "model_call_failed" else INVALID_OUTPUT_RATIONALE
                )
                errs = (out or {}).get("errors", [])
                stats["invalid_output_rows"] += 1
                rows.append(make_invalid_output_row(
                    task, max_score, retrieved_count,
                    (out or {}).get("attempts", 0), model_id,
                    reason=reason, rationale=rationale, errors=errs,
                ))
                errors.append(
                    f"{qid}->{task['target_twin']}: {reason} after "
                    f"{(out or {}).get('attempts', 0)} attempt(s)"
                )
            fallback_batches.append({
                "batch_id": None,
                "question_id": qid,
                "target_twin": task["target_twin"],
                "attempts": (out or {}).get("attempts", 0),
                "status": (out or {}).get("status", "invalid"),
            })
    else:
        for item in fallback_items:
            task = item["task"]
            qid = task["question_id"]
            max_score = float(item["gate"]["max_score"])
            retrieved_count = int(item["gate"]["retrieved_count"])
            outcome = outcomes.get(qid) or {}
            attempts = int(outcome.get("attempts", 0))
            reason = (
                "model_call_failed"
                if outcome.get("status") == "missing" else
                "invalid_model_output_after_retries"
            )
            rationale = (
                MODEL_CALL_FAILED_RATIONALE
                if reason == "model_call_failed" else INVALID_OUTPUT_RATIONALE
            )
            stats["invalid_output_rows"] += 1
            rows.append(make_invalid_output_row(
                task, max_score, retrieved_count, attempts, model_id,
                reason=reason, rationale=rationale,
                errors=outcome.get("errors", []),
            ))
            errors.append(
                f"{qid}->{task['target_twin']}: {reason} after {attempts} attempt(s)"
            )
    return rows, stats, errors, fallback_batches


# ---------------------------------------------------------------------------
# Batch file naming and persistence
# ---------------------------------------------------------------------------


def batch_file_id(
    mode: str,
    target_twin: str,
    theme: str,
    question_ids: Sequence[str],
    kind: str,
) -> str:
    digest = sha256_text(
        "|".join([kind, mode, target_twin, theme] + sorted(question_ids))
    )[:12]
    safe_theme = theme if theme else "NA"
    return f"{mode}__{target_twin}__{safe_theme}__{kind}__{digest}"


def write_batch_file(
    batch_dir: Path,
    batch_id: str,
    *,
    mode: str,
    target_twin: str,
    theme: str,
    batch_kind: str,
    question_ids: Sequence[str],
    results: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
) -> Path:
    payload = {
        "schema": BATCH_SCHEMA,
        "batch_id": batch_id,
        "mode": mode,
        "target_twin": target_twin,
        "theme": theme,
        "batch_kind": batch_kind,
        "question_ids": list(question_ids),
        "created_at_utc": utc_now_iso(),
        "results": list(results),
        "meta": meta,
    }
    path = batch_dir / f"{batch_id}.json"
    atomic_write_json(path, payload)
    return path


def record_rows_in_state(
    state: Dict[str, Any],
    rows: Sequence[Dict[str, Any]],
    batch_file: str,
) -> None:
    now = utc_now_iso()
    completed = state.setdefault("completed", {})
    for row in rows:
        mode = row.get("mode", "self_only")
        key = key_for(mode, str(row["question_id"]), str(row["target_twin"]))
        completed[key] = {
            "key": key,
            "mode": mode,
            "question_id": row["question_id"],
            "target_twin": row["target_twin"],
            "batch_file": batch_file,
            "completed_at_utc": now,
            "row": row,
        }


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Query the six pre-cutoff digital twins with extracted reverse "
            "questions (local endpoints + local pre-cutoff RAG only)."
        )
    )
    parser.add_argument(
        "--mode", choices=MODES, default="self_only",
        help="self_only: twin answers own leader's questions; "
             "full_matrix: sampled questions answered by all 6 twins.",
    )
    parser.add_argument(
        "--per-theme", type=int, default=6,
        help="full_matrix sampling: top N highest-salience questions per "
             "theme (allowed 5-8, default 6).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1,
        help="Questions per LLM call (1-5; 1 = unbatched default).",
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="Concurrent batch calls (recommended 4-6).",
    )
    parser.add_argument(
        "--min-score", type=float, default=0.40,
        help="Retrieval relevance gate on max cosine score.",
    )
    parser.add_argument(
        "--top-k", type=int, default=4,
        help="Number of RAG chunks retrieved per question/twin.",
    )
    parser.add_argument(
        "--profile", default="gemma",
        help="Local LLM profile from endpoints.py (gemma|qwen).",
    )
    parser.add_argument(
        "--model", default="",
        help="Explicit local model id (defaults to the profile model).",
    )
    parser.add_argument(
        "--timeout", type=float, default=240.0,
        help="Per-call timeout in seconds.",
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Smoke limit: process at most N tasks (evenly spread, 0=all).",
    )
    parser.add_argument(
        "--max-retries", type=int, default=2,
        help="Validation retries with compact error feedback (default 2).",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--chunk-max-chars", type=int, default=360,
        help="Max chars of each retrieved chunk shown in the prompt.",
    )
    parser.add_argument(
        "--input", default=str(INPUT_PATH),
        help="Input extracted_questions.jsonl path.",
    )
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True,
        help="Skip completed keys (mode, question_id, target_twin).",
    )
    parser.add_argument(
        "--retrieval-only", action="store_true",
        help="Populate retrieval cache and report gate stats; no LLM calls.",
    )
    parser.add_argument(
        "--finalize-only", action="store_true",
        help="Rebuild twin_votes.jsonl + manifest from checkpoint state and "
             "verify, without LLM/retrieval work.",
    )
    args = parser.parse_args(argv)
    if not (1 <= args.batch_size <= 5):
        parser.error("--batch-size must be between 1 and 5")
    if not (1 <= args.workers <= 16):
        parser.error("--workers must be between 1 and 16")
    if not (5 <= args.per_theme <= 8):
        parser.error("--per-theme must be between 5 and 8")
    if args.top_k < 1:
        parser.error("--top-k must be >= 1")
    if args.max_retries < 0:
        parser.error("--max-retries must be >= 0")
    if args.limit < 0:
        parser.error("--limit must be >= 0")
    return args


def _summarize_gate_stats(
    tasks: Sequence[Dict[str, Any]],
    cache: Dict[str, Any],
    min_score: float,
    top_k: int,
) -> Dict[str, Any]:
    counts = {"pass": 0, "no_chunks": 0, "below_min_score": 0,
              "retrieval_error": 0, "missing_cache": 0}
    per_twin: Dict[str, Dict[str, Any]] = {
        twin: {"tasks": 0, "pass": 0, "below_min_score": 0, "no_chunks": 0,
               "max_score_max": 0.0}
        for twin in LEADERS
    }
    for task in tasks:
        twin = task["target_twin"]
        rec = per_twin[twin]
        rec["tasks"] += 1
        entry = lookup_retrieval(cache, task, top_k)
        gate = evaluate_gate(entry, min_score)
        status = gate["status"]
        counts[status] = counts.get(status, 0) + 1
        if status == "pass":
            rec["pass"] += 1
        elif status == "below_min_score":
            rec["below_min_score"] += 1
        elif status == "no_chunks":
            rec["no_chunks"] += 1
        rec["max_score_max"] = max(
            rec["max_score_max"], float(gate.get("max_score", 0.0))
        )
    return {"counts": counts, "per_twin": per_twin}


def _collect_gather(
    args: argparse.Namespace,
    extracted_rows: Sequence[Dict[str, Any]],
    tasks_all: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Retrieve + gate for tasks; return tasks with gate info and cache."""
    t0 = time.time()
    cache = ensure_retrieval_cache(tasks_all, top_k=args.top_k)
    print(f"[retrieval] cache ready in {time.time() - t0:.1f}s", flush=True)
    return tasks_all, cache


def execute_llm_jobs(
    *,
    tasks: Sequence[Dict[str, Any]],
    cache: Dict[str, Any],
    args: argparse.Namespace,
    state: Dict[str, Any],
    extracted_rows: Sequence[Dict[str, Any]],
    model_id: str,
    backend: Any,
) -> None:
    """Create gated rows, run LLM batches concurrently, update checkpoints."""
    completed = state.setdefault("completed", {})
    pending: List[Dict[str, Any]] = []
    skipped = 0
    for task in tasks:
        key = key_for(task["mode"], task["question_id"], task["target_twin"])
        if args.resume and key in completed:
            existing = completed[key].get("row")
            if isinstance(existing, dict) and not validate_row_schema(existing):
                skipped += 1
                continue
        pending.append(task)
    print(
        f"[run] mode={args.mode}: {len(tasks)} tasks, {skipped} already "
        f"completed, {len(pending)} pending",
        flush=True,
    )
    if not pending:
        return

    # Gate every pending task using cached retrieval.
    gated_rows: List[Dict[str, Any]] = []
    supported_items: List[Dict[str, Any]] = []
    gate_counts = {"pass": 0, "below_min_score": 0, "no_chunks": 0,
                   "retrieval_error": 0, "missing_cache": 0}
    for task in pending:
        entry = lookup_retrieval(cache, task, args.top_k)
        gate = evaluate_gate(entry, args.min_score)
        gate_counts[gate["status"]] = gate_counts.get(gate["status"], 0) + 1
        if gate["status"] == "pass":
            supported_items.append({
                "task": task,
                "gate": gate,
                "evidence": gate["evidence"],
            })
        else:
            row = make_gated_unsupported_row(task, gate)
            gated_rows.append(row)
    print(
        "[gate] " + ", ".join(f"{k}={v}" for k, v in gate_counts.items()),
        flush=True,
    )

    # Persist retrieval-gated UNSUPPORTED rows grouped per (twin, theme).
    if gated_rows:
        by_group: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for row in gated_rows:
            by_group.setdefault((row["target_twin"], row["theme"]), []).append(row)
        for (twin, theme), rows in sorted(by_group.items()):
            qids = [r["question_id"] for r in rows]
            bid = batch_file_id(args.mode, twin, theme, qids, "gate")
            path = write_batch_file(
                BATCH_DIR, bid,
                mode=args.mode, target_twin=twin, theme=theme,
                batch_kind="retrieval_gate",
                question_ids=qids,
                results=rows,
                meta={
                    "min_score": args.min_score,
                    "top_k": args.top_k,
                    "gate_status_counts": {
                        reason: sum(
                            1 for x in rows
                            if x.get("unsupported_reason") == reason
                        )
                        for reason in sorted({
                            str(x.get("unsupported_reason", "unknown"))
                            for x in rows
                        })
                    },
                },
            )
            record_rows_in_state(state, rows, rel_to_project(path))
            gate_stats = {
                "retrieval_gate_rows": sum(
                    1 for r in rows
                    if r.get("unsupported_reason") in ("below_min_score", "no_retrieved_chunks")
                ),
                "retrieval_error_rows": sum(
                    1 for r in rows if r.get("unsupported_reason") == "retrieval_error"
                ),
            }
            merge_run_stats(state, gate_stats)
            save_state(state)
            write_merged_votes(state, extracted_rows)
            print(
                f"[gate-saved] {twin}/{theme}: {len(rows)} UNSUPPORTED rows -> "
                f"{path.name}",
                flush=True,
            )

    if not supported_items:
        print("[llm] no supported items to send to the LLM", flush=True)
        return

    # Build batches grouped by (target_twin, theme), deterministic order.
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for item in supported_items:
        task = item["task"]
        groups.setdefault((task["target_twin"], task["theme"]), []).append(item)
    jobs: List[Dict[str, Any]] = []
    for (twin, theme), items in sorted(groups.items()):
        items.sort(key=lambda it: str(it["task"]["question_id"]))
        for start in range(0, len(items), args.batch_size):
            chunk = items[start:start + args.batch_size]
            qids = [it["task"]["question_id"] for it in chunk]
            bid = batch_file_id(args.mode, twin, theme, qids, "llm")
            jobs.append({"batch_id": bid, "twin": twin, "theme": theme,
                         "items": chunk, "qids": qids})

    run_started = time.time()
    jobs_done = 0
    total_jobs = len(jobs)
    print(
        f"[llm] dispatching {total_jobs} batch job(s) "
        f"(batch_size={args.batch_size}, workers={args.workers}, "
        f"model={model_id})",
        flush=True,
    )

    def single_runner(item: Dict[str, Any]) -> Dict[str, Any]:
        return call_and_validate_batch(
            [item],
            backend=backend,
            model_id=model_id,
            chunk_max_chars=args.chunk_max_chars,
            max_retries=args.max_retries,
            temperature=args.temperature,
            seed=args.seed,
        )

    def run_job(job: Dict[str, Any]) -> Dict[str, Any]:
        started = time.time()
        batch_items = job["items"]
        result = call_and_validate_batch(
            batch_items,
            backend=backend,
            model_id=model_id,
            chunk_max_chars=args.chunk_max_chars,
            max_retries=args.max_retries,
            temperature=args.temperature,
            seed=args.seed,
        )
        rows, fstats, ferrors, _ = finalize_outcome_rows(
            batch_items,
            result["outcomes"],
            max_retries=args.max_retries,
            model_id=model_id,
            chunk_max_chars=args.chunk_max_chars,
            batch_size=args.batch_size,
            backend=backend,
            temperature=args.temperature,
            seed=args.seed,
            allow_single_fallback=True,
            runner=single_runner,
        )
        stats = {
            "llm_requests": result["stats"].get("llm_requests", 0),
            "llm_successes": result["stats"].get("llm_successes", 0),
            "llm_errors": result["stats"].get("llm_errors", 0),
            "validation_retries": result["stats"].get("validation_retries", 0),
        }
        for k, v in fstats.items():
            stats[k] = stats.get(k, 0) + int(v)
        errors = [f"{job['batch_id']}: {e}" for e in result.get("errors", [])]
        errors.extend(ferrors)
        return {
            "job": job,
            "rows": rows,
            "stats": stats,
            "errors": errors,
            "validation_feedback": result.get("validation_feedback", []),
            "duration_s": round(time.time() - started, 2),
            "transport_failed": result.get("transport_failed", False),
        }

    # Newest state handles concurrency: results are persisted in the main
    # thread as futures complete, so writes/merges are serialized.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {pool.submit(run_job, job): job for job in jobs}
        for future in as_completed(future_map):
            job = future_map[future]
            try:
                out = future.result()
            except Exception as exc:  # noqa: BLE001
                # Defensive: convert catastrophic worker failure into
                # explicit invalid rows (never fabricate a stance).
                err_msg = f"{type(exc).__name__}: {str(exc)[:250]}"
                rows = []
                for item in job["items"]:
                    task = item["task"]
                    rows.append(make_invalid_output_row(
                        task,
                        float(item["gate"]["max_score"]),
                        int(item["gate"]["retrieved_count"]),
                        0, model_id,
                        reason="worker_exception",
                        rationale=INVALID_OUTPUT_RATIONALE,
                        errors=[err_msg],
                    ))
                out = {
                    "job": job,
                    "rows": rows,
                    "stats": {"invalid_output_rows": len(rows), "llm_errors": 1},
                    "errors": [f"{job['batch_id']}: {err_msg}"],
                    "duration_s": 0.0,
                    "transport_failed": True,
                }
            rows = out["rows"]
            path = write_batch_file(
                BATCH_DIR, job["batch_id"],
                mode=args.mode, target_twin=job["twin"], theme=job["theme"],
                batch_kind="llm",
                question_ids=job["qids"],
                results=rows,
                meta={
                    "profile": args.profile,
                    "model": model_id,
                    "batch_size": args.batch_size,
                    "min_score": args.min_score,
                    "top_k": args.top_k,
                    "duration_s": out["duration_s"],
                    "stats": out["stats"],
                    "prompt_label_mapping": "C1..Ck -> retrieved chunk_id in final rows",
                    "model_output_format": "compact JSON rows [index,vote,stance,rationale,\"C1,C2\"]",
                    "validation_feedback_samples": out.get("validation_feedback", [])[-5:],
                },
            )
            record_rows_in_state(state, rows, rel_to_project(path))
            merge_run_stats(state, out["stats"])
            merge_run_stats(state, {
                "batches_completed": 1,
                "errors": [
                    {"timestamp_utc": utc_now_iso(), "message": e[:300]}
                    for e in out["errors"]
                ],
            })
            save_state(state)
            write_merged_votes(state, extracted_rows)
            jobs_done += 1
            elapsed = time.time() - run_started
            votes = [r["vote"] for r in rows]
            vote_tally = {v: votes.count(v) for v in VOTES if votes.count(v)}
            print(
                f"[batch {jobs_done}/{total_jobs}] {job['twin']}/{job['theme']} "
                f"{len(rows)} rows {vote_tally} "
                f"in {out['duration_s']}s (elapsed {elapsed:.0f}s)",
                flush=True,
            )
            if out["errors"]:
                for e in out["errors"][:3]:
                    print(f"    ! {e}", flush=True)


# ---------------------------------------------------------------------------
# Manifest and final validation
# ---------------------------------------------------------------------------


def count_by(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in rows:
        value = str(row.get(key, ""))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def per_entity_vote_matrix(
    rows: Sequence[Dict[str, Any]], key: str
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        entity = str(row.get(key, ""))
        rec = out.setdefault(entity, {"total": 0, **{v: 0 for v in VOTES}})
        rec["total"] += 1
        vote = str(row.get("vote", ""))
        if vote in VOTES:
            rec[vote] += 1
    return dict(sorted(out.items()))


def by_mode_breakdown(
    rows: Sequence[Dict[str, Any]], key: str
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for mode in sorted({str(r.get("mode", "self_only")) for r in rows}):
        subset = [r for r in rows if str(r.get("mode", "self_only")) == mode]
        out[mode] = {
            "total": len(subset),
            "by_vote": count_by(subset, "vote"),
            "by_" + key: per_entity_vote_matrix(subset, key),
        }
    return out


def compute_retrieval_stats(
    rows: Sequence[Dict[str, Any]],
    cache: Dict[str, Any],
    min_score: float,
) -> Dict[str, Any]:
    store_counts = cache.get("store_chunk_counts", {})
    per_twin: Dict[str, Any] = {}
    for twin in LEADERS:
        twin_rows = [r for r in rows if r.get("target_twin") == twin]
        scores = [float(r.get("retrieval_max_score", 0.0) or 0.0) for r in twin_rows]
        provided = [
            len(r.get("rag_ids") or []) for r in twin_rows
        ]
        exact_below = sum(
            1 for r in twin_rows if r.get("unsupported_reason") == "below_min_score"
        )
        no_chunks = sum(
            1 for r in twin_rows
            if r.get("unsupported_reason") == "no_retrieved_chunks"
        )
        ret_errors = sum(
            1 for r in twin_rows if r.get("unsupported_reason") == "retrieval_error"
        )
        passed = sum(1 for s in scores if s >= float(min_score))
        per_twin[twin] = {
            "target_twin": twin,
            "agent_id": TWIN_AGENT_IDS[twin],
            "store_path": rel_to_project(
                RAG_ROOT / TWIN_AGENT_IDS[twin] / "rag" / "qdrant"
            ),
            "store_chunk_count": store_counts.get(twin),
            "rows_evaluated": len(twin_rows),
            "retrieval_max_score_min": round(min(scores), 6) if scores else None,
            "retrieval_max_score_median": round(statistics.median(scores), 6) if scores else None,
            "retrieval_max_score_mean": round(statistics.mean(scores), 6) if scores else None,
            "retrieval_max_score_max": round(max(scores), 6) if scores else None,
            "passed_min_score_gate": passed,
            "gated_below_min_score": exact_below,
            "gated_no_chunks": no_chunks,
            "retrieval_errors": ret_errors,
            "avg_rag_ids_per_row": round(statistics.mean(provided), 3) if provided else 0.0,
        }
    all_scores = [float(r.get("retrieval_max_score", 0.0) or 0.0) for r in rows]
    return {
        "embedding_model": cache.get("embedding_model", "BAAI/bge-m3"),
        "collection": "persona_memory",
        "store_root": rel_to_project(RAG_ROOT),
        "audit_ref": {
            "path": rel_to_project(AUDIT_PATH),
            "cutoff_date": CUTOFF_DATE,
        },
        "cache_path": rel_to_project(RETRIEVAL_CACHE_PATH),
        "cache_entries_total": len(cache.get("entries", {})),
        "min_score_gate": float(min_score),
        "overall": {
            "rows": len(rows),
            "max_score_min": round(min(all_scores), 6) if all_scores else None,
            "max_score_median": round(statistics.median(all_scores), 6) if all_scores else None,
            "max_score_max": round(max(all_scores), 6) if all_scores else None,
            "rows_at_or_above_min_score": sum(
                1 for s in all_scores if s >= float(min_score)
            ),
        },
        "per_twin": per_twin,
    }


def validate_final_rows(
    rows: Sequence[Dict[str, Any]],
    extracted_rows: Sequence[Dict[str, Any]],
    cache: Dict[str, Any],
    *,
    top_k: int,
    requested_mode: str,
) -> Dict[str, Any]:
    extracted_by_id = {str(r["question_id"]): r for r in extracted_rows}
    retrieval_index = build_retrieval_index(cache, rows, top_k)
    errors: List[str] = []
    warnings: List[str] = []
    seen: Dict[Tuple[str, str, str], int] = {}
    duplicate_keys: List[str] = []
    schema_invalid = 0
    foreign_script_rows = 0
    non_greek_rationale = 0
    for idx, row in enumerate(rows):
        row_errors = validate_row_schema(row, extracted_by_id, retrieval_index)
        if row_errors:
            schema_invalid += 1
            errors.append(f"row {idx} ({row.get('question_id')}): {row_errors}")
        mode = str(row.get("mode", "self_only"))
        key = (mode, str(row.get("question_id")), str(row.get("target_twin")))
        if key in seen:
            duplicate_keys.append(f"{key} at rows {seen[key]} and {idx}")
        else:
            seen[key] = idx
        rationale = row.get("rationale")
        if isinstance(rationale, str):
            if _FOREIGN_SCRIPT_RE.search(rationale):
                foreign_script_rows += 1
            if not _GREEK_RE.search(rationale):
                non_greek_rationale += 1
                warnings.append(
                    f"row {idx} ({row.get('question_id')}->{row.get('target_twin')}): "
                    "rationale has no Greek characters"
                )
    if duplicate_keys:
        errors.append(f"duplicate keys: {duplicate_keys[:10]}")

    # Expected task keys for self_only (and requested full_matrix).
    self_only_expected = [
        key_for("self_only", str(r["question_id"]), str(r["source_leader"]))
        for r in extracted_rows
    ]
    present_self_only = {
        key_for(str(r.get("mode", "self_only")), str(r.get("question_id")), str(r.get("target_twin")))
        for r in rows
    }
    pending_self_only = [k for k in self_only_expected if k not in present_self_only]
    self_only_coverage = {
        "expected": len(self_only_expected),
        "present": len(self_only_expected) - len(pending_self_only),
        "pending": len(pending_self_only),
        "complete": not pending_self_only,
    }

    # Full-matrix coverage for the requested per-theme (computed elsewhere).
    modes_present = sorted({str(r.get("mode", "self_only")) for r in rows})
    failure_rows = [
        r for r in rows
        if r.get("unsupported_reason") in (
            "invalid_model_output_after_retries",
            "model_call_failed",
            "worker_exception",
            "retrieval_error",
        )
    ]
    validation = {
        "passed": not errors,
        "errors": errors[:100],
        "warnings": warnings[:50],
        "schema_invalid_rows": schema_invalid,
        "duplicate_keys": duplicate_keys[:50],
        "rows_total": len(rows),
        "modes_present": modes_present,
        "self_only_coverage": self_only_coverage,
        "pending_self_only_keys": pending_self_only,
        "failure_rows": [
            {
                "mode": r.get("mode"),
                "question_id": r.get("question_id"),
                "target_twin": r.get("target_twin"),
                "unsupported_reason": r.get("unsupported_reason"),
            }
            for r in failure_rows
        ],
        "failure_row_count": len(failure_rows),
        "foreign_script_violation_rows": foreign_script_rows,
        "rows_without_greek_rationale": non_greek_rationale,
        "greek_query_preserved": all(
            ("retrieval_query" not in r)
            or r.get("retrieval_query")
            == extracted_by_id.get(str(r.get("question_id")), {}).get("reverse_question")
            for r in rows
            if str(r.get("question_id")) in extracted_by_id
        ),
        "requested_mode": requested_mode,
    }
    return validation


def build_manifest(
    *,
    args: argparse.Namespace,
    extracted_rows: Sequence[Dict[str, Any]],
    rows: Sequence[Dict[str, Any]],
    state: Dict[str, Any],
    cache: Dict[str, Any],
    backend_info: Optional[Dict[str, Any]],
    input_path: Path,
    invocation_started_utc: str,
    invocation_mode_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    validation = validate_final_rows(
        rows, extracted_rows, cache, top_k=args.top_k, requested_mode=args.mode
    )
    sample_def = None
    if args.mode == "full_matrix":
        sample_def = full_matrix_sample_definition(extracted_rows, args.per_theme)
    else:
        # Also compute default sample definition for reporting.
        sample_def = full_matrix_sample_definition(extracted_rows, args.per_theme)

    full_matrix_rows = [
        r for r in rows if str(r.get("mode", "self_only")) == "full_matrix"
    ]
    expected_full_matrix_keys: List[str] = []
    for theme, qids in sample_def["sample_question_ids_by_theme"].items():
        for qid in qids:
            for twin in LEADERS:
                expected_full_matrix_keys.append(key_for("full_matrix", qid, twin))
    present_keys = {
        key_for(str(r.get("mode", "self_only")), str(r.get("question_id")), str(r.get("target_twin")))
        for r in rows
    }
    pending_full_matrix = [
        k for k in expected_full_matrix_keys if k not in present_keys
    ]
    full_matrix_status = (
        "not_executed" if not full_matrix_rows else
        ("completed" if not pending_full_matrix else "partial")
    )

    # Pending self_only: list all if requested mode is self_only and small;
    # otherwise count only.
    validation_pending_self_only = validation["pending_self_only_keys"]
    pending_keys_for_manifest = (
        validation_pending_self_only if args.mode == "self_only" else []
    )
    if args.mode == "self_only":
        pending_full_list = validation_pending_self_only
    else:
        pending_full_list = (
            pending_full_matrix if full_matrix_rows else []
        )

    unsupported_reason_counts = {
        str(r.get("unsupported_reason", "unknown")): sum(
            1 for x in rows if str(x.get("unsupported_reason", "unknown"))
            == str(r.get("unsupported_reason", "unknown"))
            and x.get("vote") == "UNSUPPORTED"
        )
        for r in rows if r.get("vote") == "UNSUPPORTED"
    }
    unsupported_rows = [r for r in rows if r.get("vote") == "UNSUPPORTED"]
    run_stats = dict(state.get("run_stats", {}))
    run_stats.pop("errors", None)
    error_entries = list(state.get("run_stats", {}).get("errors", []))

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "generated_at_utc": utc_now_iso(),
        "invocation_started_utc": invocation_started_utc,
        "input": {
            "path": rel_to_project(input_path),
            "sha256": sha256_file(input_path),
            "rows": len(extracted_rows),
            "by_leader": count_by(extracted_rows, "source_leader"),
            "by_theme": count_by(extracted_rows, "theme"),
        },
        "output": {
            "path": rel_to_project(VOTES_PATH),
            "rows": len(rows),
            "sha256": sha256_file(VOTES_PATH) if VOTES_PATH.is_file() else None,
        },
        "invocation": {
            "mode": args.mode,
            "profile": args.profile,
            "model_requested": args.model or DEFAULT_MODELS.get(args.profile, ""),
            "batch_size": args.batch_size,
            "workers": args.workers,
            "min_score": args.min_score,
            "top_k": args.top_k,
            "per_theme": args.per_theme,
            "timeout_s": args.timeout,
            "limit": args.limit,
            "resume": bool(args.resume),
            "max_retries": args.max_retries,
            "temperature": args.temperature,
            "seed": args.seed,
            "chunk_max_chars": args.chunk_max_chars,
            "rag_id_prompt_mapping": (
                "Prompt shows compact labels C1..Ck per question; final "
                "rag_ids contain the actual retrieved chunk_ids mapped back."
            ),
            "model_output_format": (
                "Compact JSON array rows [[local_index, vote, stance, "
                "rationale, \"C1,C2\"], ...]; parsed and strictly validated "
                "into the final row contract."
            ),
        },
        "endpoint": {
            "network_policy": "local-vllm-only",
            "profile": (backend_info or {}).get("profile", args.profile),
            "provider": (backend_info or {}).get("provider"),
            "base_url": (backend_info or {}).get("base_url"),
            "profile_model": (backend_info or {}).get("profile_model"),
            "served_model": (backend_info or {}).get("served_model"),
            "advertised_models": (backend_info or {}).get("advertised_models"),
            "timeout_s": (backend_info or {}).get("timeout_s", args.timeout),
        },
        "retrieval": compute_retrieval_stats(rows, cache, args.min_score),
        "counts": {
            "total": len(rows),
            "by_vote": count_by(rows, "vote"),
            "by_mode": count_by(rows, "mode"),
            "by_mode_vote": {
                mode: count_by(
                    [r for r in rows if str(r.get("mode", "self_only")) == mode],
                    "vote",
                )
                for mode in sorted({str(r.get("mode", "self_only")) for r in rows})
            },
            "by_source_leader": per_entity_vote_matrix(rows, "source_leader"),
            "by_target_twin": per_entity_vote_matrix(rows, "target_twin"),
            "by_leader": per_entity_vote_matrix(rows, "target_twin"),
            "by_theme": per_entity_vote_matrix(rows, "theme"),
            "by_mode_source_leader": by_mode_breakdown(rows, "source_leader"),
            "by_mode_target_twin": by_mode_breakdown(rows, "target_twin"),
            "by_mode_theme": by_mode_breakdown(rows, "theme"),
        },
        "unsupported": {
            "count": len(unsupported_rows),
            "by_reason": dict(sorted(unsupported_reason_counts.items())),
            "by_target_twin": count_by(unsupported_rows, "target_twin"),
            "by_source_leader": count_by(unsupported_rows, "source_leader"),
            "by_theme": count_by(unsupported_rows, "theme"),
            "reasons_legend": {
                "no_retrieved_chunks": "Retrieval returned zero chunks; LLM not called.",
                "below_min_score": "Max retrieval cosine score below --min-score; LLM not called.",
                "retrieval_error": "Retrieval raised an error after retry; no stance fabricated.",
                "model_unsupported": "Retrieval passed gate but twin judged evidence insufficient; stance null.",
                "invalid_model_output_after_retries": "Model output failed strict validation after retries; no stance fabricated.",
                "model_call_failed": "Local model call failed after retries; no stance fabricated.",
                "worker_exception": "Unhandled worker exception; no stance fabricated.",
            },
        },
        "retrieval_gate": {
            "min_score": args.min_score,
            "top_k": args.top_k,
            "rule": (
                "If no chunks or retrieval_max_score < min_score => "
                "vote=UNSUPPORTED, stance=null, rag_ids=[], LLM never called; "
                "never default to NEUTRAL/0.0."
            ),
        },
        "run_stats": run_stats,
        "errors": {
            "count": len(error_entries),
            "recent": error_entries[-25:],
        },
        "full_matrix": {
            "implemented": True,
            "executed": bool(full_matrix_rows),
            "status": full_matrix_status,
            "rows": len(full_matrix_rows),
            "sample_definition": sample_def,
            "expected_rows_if_complete": len(expected_full_matrix_keys),
            "pending_rows": len(pending_full_matrix),
            "pending_keys": (
                pending_full_matrix[:50] if full_matrix_rows else []
            ),
            "pending_keys_truncated": bool(full_matrix_rows and len(pending_full_matrix) > 50),
            "note": (
                "full_matrix is implemented and resumable via "
                "'--mode full_matrix --per-theme N' (N in 5..8). It is "
                "reported as not_executed when no full_matrix rows are "
                "present (the required default run is self_only)."
            ),
        },
        "modes": {
            "self_only": {
                "rows": sum(
                    1 for r in rows if str(r.get("mode", "self_only")) == "self_only"
                ),
                "expected_rows": len(extracted_rows),
                "complete": validation["self_only_coverage"]["complete"],
                "pending_rows": validation["self_only_coverage"]["pending"],
            },
            "full_matrix": {
                "rows": len(full_matrix_rows),
                "expected_rows_if_started": len(expected_full_matrix_keys),
                "status": full_matrix_status,
                "per_theme": args.per_theme,
            },
        },
        "validation": {
            **validation,
            "pending_keys": pending_keys_for_manifest,
            "pending_keys_truncated": False,
            "self_only_pending_list": (
                validation_pending_self_only
                if len(validation_pending_self_only) <= 200 else
                validation_pending_self_only[:200]
            ),
            "full_matrix_pending_list": (
                pending_full_list if len(pending_full_list) <= 200
                else pending_full_list[:200]
            ),
        },
        "timestamps": {
            "state_created_utc": state.get("created_at_utc"),
            "state_updated_utc": state.get("updated_at_utc"),
            "manifest_generated_utc": utc_now_iso(),
        },
    }
    if invocation_mode_stats:
        manifest["current_invocation"] = invocation_mode_stats
    return manifest


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _finalize_args_from_existing(
    args: argparse.Namespace, existing_manifest: Dict[str, Any]
) -> argparse.Namespace:
    """Preserve the original run settings when invoked with --finalize-only."""
    eff = argparse.Namespace(**vars(args))
    inv = existing_manifest.get("invocation")
    if isinstance(inv, dict):
        for key in (
            "mode", "profile", "model_requested", "batch_size", "workers",
            "min_score", "top_k", "per_theme", "timeout_s", "limit",
            "resume", "max_retries", "temperature", "seed",
            "chunk_max_chars",
        ):
            if key not in inv:
                continue
            if key == "mode":
                if inv[key] in MODES:
                    eff.mode = inv[key]
            elif key == "model_requested":
                eff.model = str(inv[key] or "")
            elif key == "timeout_s":
                eff.timeout = float(inv[key])
            elif hasattr(eff, key):
                setattr(eff, key, inv[key])
    return eff


def run_finalize(
    args: argparse.Namespace,
    extracted_rows: Sequence[Dict[str, Any]],
    input_path: Path,
    *,
    backend_info: Optional[Dict[str, Any]],
    invocation_started_utc: str,
    invocation_mode_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    state = load_state()
    recovered_batches = recover_from_batch_files(state)
    recovered_votes = recover_from_existing_votes(state)
    if recovered_batches or recovered_votes:
        save_state(state)
    cache = load_retrieval_cache()
    rows = write_merged_votes(state, extracted_rows)

    existing_manifest: Optional[Dict[str, Any]] = None
    if invocation_mode_stats is None:
        # --finalize-only: keep the original invocation/endpoint provenance
        # and run settings instead of overwriting them with CLI defaults.
        loaded = load_json(MANIFEST_PATH)
        if isinstance(loaded, dict):
            existing_manifest = loaded
    effective_args = args
    if existing_manifest is not None:
        effective_args = _finalize_args_from_existing(args, existing_manifest)
        if backend_info is None and isinstance(existing_manifest.get("endpoint"), dict):
            backend_info = existing_manifest["endpoint"]

    effective_started = invocation_started_utc
    if existing_manifest is not None and existing_manifest.get("invocation_started_utc"):
        effective_started = str(existing_manifest["invocation_started_utc"])

    manifest = build_manifest(
        args=effective_args,
        extracted_rows=extracted_rows,
        rows=rows,
        state=state,
        cache=cache,
        backend_info=backend_info,
        input_path=input_path,
        invocation_started_utc=effective_started,
        invocation_mode_stats=invocation_mode_stats,
    )
    if existing_manifest is not None:
        if isinstance(existing_manifest.get("invocation"), dict):
            manifest["invocation"] = existing_manifest["invocation"]
        if existing_manifest.get("current_invocation"):
            manifest["current_invocation"] = existing_manifest["current_invocation"]
    atomic_write_json(MANIFEST_PATH, manifest)
    return manifest


def print_summary(manifest: Dict[str, Any]) -> None:
    counts = manifest.get("counts", {})
    print("\n=== twin_votes summary ===", flush=True)
    print(f"rows: {counts.get('total')}", flush=True)
    print(f"by_vote: {counts.get('by_vote')}", flush=True)
    print(f"by_mode: {counts.get('by_mode')}", flush=True)
    print(f"by_theme: {json.dumps(counts.get('by_theme'), ensure_ascii=False)}", flush=True)
    print(
        f"by_target_twin: {json.dumps(counts.get('by_target_twin'), ensure_ascii=False)}",
        flush=True,
    )
    print(
        f"by_source_leader: {json.dumps(counts.get('by_source_leader'), ensure_ascii=False)}",
        flush=True,
    )
    uns = manifest.get("unsupported", {})
    print(f"UNSUPPORTED total: {uns.get('count')} reasons: {uns.get('by_reason')}", flush=True)
    fm = manifest.get("full_matrix", {})
    print(
        f"full_matrix: status={fm.get('status')} rows={fm.get('rows')} "
        f"expected={fm.get('expected_rows_if_complete')}",
        flush=True,
    )
    val = manifest.get("validation", {})
    print(
        f"validation: passed={val.get('passed')} schema_invalid={val.get('schema_invalid_rows')} "
        f"duplicates={len(val.get('duplicate_keys') or [])} "
        f"self_only_coverage={val.get('self_only_coverage')} "
        f"failure_rows={val.get('failure_row_count')}",
        flush=True,
    )
    if val.get("errors"):
        print(f"validation errors (first 10): {val['errors'][:10]}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    invocation_started_utc = utc_now_iso()
    run_started = time.time()
    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path
    extracted_rows = load_extracted_questions(input_path)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    BATCH_DIR.mkdir(parents=True, exist_ok=True)

    if args.finalize_only:
        manifest = run_finalize(
            args, extracted_rows, input_path,
            backend_info=None,
            invocation_started_utc=invocation_started_utc,
        )
        print_summary(manifest)
        print(f"[finalize] wrote {rel_to_project(VOTES_PATH)} and "
              f"{rel_to_project(MANIFEST_PATH)}", flush=True)
        return 0

    state = load_state()
    recovered_batches = recover_from_batch_files(state)
    recovered_votes = recover_from_existing_votes(state)
    if recovered_batches or recovered_votes:
        print(
            f"[resume] recovered {recovered_batches} batch row(s) and "
            f"{recovered_votes} vote row(s) into state",
            flush=True,
        )
        save_state(state)

    tasks_all = build_tasks(extracted_rows, args.mode, args.per_theme)
    if args.mode == "full_matrix":
        state["modes"]["full_matrix"] = {
            "per_theme": args.per_theme,
            "sample_definition": full_matrix_sample_definition(
                extracted_rows, args.per_theme
            ),
            "updated_at_utc": utc_now_iso(),
        }
    state["modes"].setdefault("self_only", {
        "description": "every extracted question answered by its source_leader's twin",
        "expected_rows": len(extracted_rows),
    })
    state["modes"].setdefault("full_matrix", {
        "description": "top per-theme highest-salience questions answered by all 6 twins",
        "per_theme": args.per_theme,
        "sample_definition": full_matrix_sample_definition(
            extracted_rows, args.per_theme
        ),
    })
    save_state(state)

    selected_tasks = even_spread(tasks_all, args.limit) if args.limit else list(tasks_all)
    print(
        f"[start] input={rel_to_project(input_path)} rows={len(extracted_rows)} "
        f"mode={args.mode} tasks={len(selected_tasks)}/{len(tasks_all)} "
        f"min_score={args.min_score} top_k={args.top_k} "
        f"batch_size={args.batch_size} workers={args.workers}",
        flush=True,
    )

    # Ensure retrieval cache is populated for selected tasks.
    cache = ensure_retrieval_cache(selected_tasks, top_k=args.top_k)
    gate_summary = _summarize_gate_stats(
        selected_tasks, cache, args.min_score, args.top_k
    )
    print(
        f"[gate-summary] {gate_summary['counts']}",
        flush=True,
    )
    if args.retrieval_only:
        print(f"[retrieval-only] done in {time.time() - run_started:.1f}s", flush=True)
        return 0

    # Determine whether any LLM work is needed before resolving the backend.
    completed = state.get("completed", {})
    pending_tasks: List[Dict[str, Any]] = []
    for task in selected_tasks:
        key = key_for(task["mode"], task["question_id"], task["target_twin"])
        if args.resume and key in completed:
            existing = completed[key].get("row")
            if isinstance(existing, dict) and not validate_row_schema(existing):
                continue
        pending_tasks.append(task)
    needs_llm = any(
        evaluate_gate(lookup_retrieval(cache, t, args.top_k), args.min_score)["status"] == "pass"
        for t in pending_tasks
    )

    backend_info: Optional[Dict[str, Any]] = None
    backend: Any = None
    model_id = args.model or DEFAULT_MODELS.get(args.profile, "")
    if needs_llm:
        backend, backend_info = build_backend(args.profile, args.model, args.timeout)
        model_id = str(backend_info.get("served_model") or model_id)
        print(
            f"[backend] profile={backend_info.get('profile')} "
            f"served_model={model_id} endpoint={backend_info.get('base_url')} "
            f"(network_policy={backend_info.get('network_policy')})",
            flush=True,
        )
    else:
        print("[backend] no pending supported items; backend not contacted", flush=True)

    if pending_tasks:
        if needs_llm and backend is not None:
            execute_llm_jobs(
                tasks=selected_tasks,
                cache=cache,
                args=args,
                state=state,
                extracted_rows=extracted_rows,
                model_id=model_id,
                backend=backend,
            )
        else:
            # Only gated/pending items remain (or all supported already done):
            # execute_llm_jobs handles gated rows without contacting backend.
            execute_llm_jobs(
                tasks=selected_tasks,
                cache=cache,
                args=args,
                state=state,
                extracted_rows=extracted_rows,
                model_id=model_id,
                backend=backend,
            )
    else:
        print("[run] nothing pending; finalizing existing artifacts", flush=True)

    invocation_stats = {
        "mode": args.mode,
        "tasks_selected": len(selected_tasks),
        "gate_summary": gate_summary["counts"],
        "gate_per_twin": gate_summary["per_twin"],
        "needs_llm": bool(needs_llm),
        "started_utc": invocation_started_utc,
        "finished_utc": utc_now_iso(),
        "wall_seconds": round(time.time() - run_started, 2),
    }

    manifest = run_finalize(
        args, extracted_rows, input_path,
        backend_info=backend_info,
        invocation_started_utc=invocation_started_utc,
        invocation_mode_stats=invocation_stats,
    )
    print_summary(manifest)
    print(
        f"[done] wall={time.time() - run_started:.1f}s "
        f"manifest={rel_to_project(MANIFEST_PATH)}",
        flush=True,
    )
    return 0 if manifest.get("validation", {}).get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
