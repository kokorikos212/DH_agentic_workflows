#!/usr/bin/env python3
"""Rebuild the Greek Parliament persona RAG database with FORTH embeddings.

This CLI reads the per-persona source payloads under
``data/parliament_corpus/personas/rag/personas/``, applies the refined
sentence-aware proposition chunker, embeds each passage through the FORTH
HTTP endpoint, and writes a model-scoped, resumable build:

    data/parliament_corpus/personas/rag/<model_slug>/
        personas/<agent_id>.json   refined payloads (clean Greek text)
        qdrant/<agent_id>/         embedded Qdrant store for that agent
        rebuild_state.json         per-agent checkpoint for --resume
        manifest.json              build summary, audits, smoke-test scores

The existing ``.../rag/bge_m3/...`` baseline and the live per-user stores
are never modified.  Each model gets its own output root and named Qdrant
collection, so 2048-d Nemotron and 768-d Nomic vectors can never mix.

Highlights
----------
* Loads ``.env`` explicitly (so ``PANGAIA_EMBED_TOKEN`` works in
  non-interactive shells); the token is never logged or written to output.
* Detects the vector dimension from the first HTTP response (``len(vec)``),
  never from a hard-coded table.
* Retries 429/5xx/timeouts with exponential backoff and honors
  ``Retry-After``.
* Strips procedural chair formulas, editorial stage directions, inline
  ``[grpar-...]``/``[epar-...]`` IDs and caption/ASR artifacts while
  preserving Greek diacritics and punctuation.
* Packs 160-word sentence windows with 30 words of sentence-aligned
  overlap; deterministic ``<parent>-sNN`` ids keep the canonical session
  prefix.
* Prepends the speaker/party/date context only to the string sent to the
  embedding endpoint; the stored payload ``text`` is the clean passage.
* Checkpoints per ``agent_id`` (``--resume`` skips completed agents) and
  audits word counts, mid-word starts and inline-ID leakage.
* Runs Greek + English retrieval smoke tests against the new store.

Examples
--------
    # Chunk/audit only, no network, no writes:
    venv/bin/python scripts/rebuild_forth_rag.py --dry-run \
        --agents kyriakos_mitsotakis_agent,alexis_tsipras_agent

    # 2-MP pilot (resumable, model-scoped output):
    venv/bin/python scripts/rebuild_forth_rag.py \
        --agents kyriakos_mitsotakis_agent,alexis_tsipras_agent

    # Full Greek Parliament payload set (855 agents):
    venv/bin/python scripts/rebuild_forth_rag.py --all-personas --resume
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "talos_src", PROJECT_ROOT / "src" / "__init__.py",
    submodule_search_locations=[str(PROJECT_ROOT / "src")])
talos_src = importlib.util.module_from_spec(_spec)
sys.modules["talos_src"] = talos_src
_spec.loader.exec_module(talos_src)

from talos_src import paths as talos_paths  # noqa: E402

talos_paths.bind_engine_paths()

from talos_src.core.rag.chunking import (  # noqa: E402
    DEFAULT_MAX_WORDS,
    DEFAULT_MIN_WORDS,
    DEFAULT_OVERLAP_WORDS,
    DEFAULT_TARGET_WORDS,
    chunk_text,
    repair_leading_text,
    split_context_prefix,
    split_sentences,
    starts_mid_word,
    sub_chunk_id,
)
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402

LOG = logging.getLogger("rebuild_forth_rag")

DEFAULT_ENDPOINT = "https://pangaia.ics.forth.gr/embeddings/v1/embed"
FORTH_PRIMARY_MODEL = "nvidia/llama-nemotron-embed-1b-v2"
FORTH_FALLBACK_MODEL = "nomic-ai/nomic-embed-text-v2-moe"
DEFAULT_TOKEN_ENV = "PANGAIA_EMBED_TOKEN"
DEFAULT_AUTH_HEADER_ENV = "PANGAIA_EMBED_AUTH_HEADER"
DEFAULT_SOURCE_ROOT = (
    PROJECT_ROOT / "data" / "parliament_corpus" / "personas" / "rag"
    / "personas")
DEFAULT_OUT_PARENT = (
    PROJECT_ROOT / "data" / "parliament_corpus" / "personas" / "rag")
DEFAULT_BGE_BASELINE = (
    PROJECT_ROOT / "data" / "parliament_corpus" / "personas" / "rag"
    / "bge_m3")
DEFAULT_PARTY_PATH = (
    PROJECT_ROOT / "data" / "parliament_corpus" / "search"
    / "party_affiliations.json")
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

SCHEMA_VERSION = "forth-refined-rag-rebuild-v1"
CHUNK_METHOD = "forth-refined-sentence-window-v1"
POINT_NAMESPACE = uuid.UUID("6f1d7d9c-3c1e-5f6a-9a0b-2f0e4f9d8c71")

# Default refined chunker parameters: 120-180 word target band, 25-30 word
# sentence-aligned overlap, tiny trailing fragments folded into the previous
# window; the hard ceiling stays 200 words as in the audited bge_m3 build.
DEFAULT_TARGET = 160
DEFAULT_OVERLAP = 30
DEFAULT_MIN = 40
DEFAULT_MAX = 200

DEFAULT_SMOKE_QUERIES: Tuple[Dict[str, str], ...] = (
    {
        "id": "housing-heating-en",
        "language": "en",
        "query": (
            "heating allowance for low-income households and property "
            "tax reduction"),
    },
    {
        "id": "hospitals-staffing-el",
        "language": "el",
        "query": (
            "χρηματοδότηση δημόσιων νοσοκομείων και προσλήψεις ιατρικού "
            "προσωπικού"),
    },
    {
        "id": "tax-property-el",
        "language": "el",
        "query": (
            "μείωση φόρου ακίνητης περιουσίας και επίδομα θέρμανσης για "
            "ευάλωτα νοικοκυριά"),
    },
)

_SESSION_KEY_RE = re.compile(r"^(grpar-\d{8}-[0-9a-f]+|epar-\d{8})")
_DATE_PREFIX_RE = re.compile(r"^(?:grpar|epar)-(\d{4})(\d{2})(\d{2})")
_INLINE_ID_RE = re.compile(
    r"\[?\b(?:grpar|epar)-[A-Za-z0-9][A-Za-z0-9-]*\]?", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_CITATION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,79}$")
_RESERVED_METADATA_KEYS = frozenset(
    {"chunk_id", "agent_id", "topic", "stance", "text"})

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_json(path: Path, payload: Any) -> None:
    text = json.dumps(
        payload, ensure_ascii=False, indent=2, sort_keys=True,
        allow_nan=False) + "\n"
    _atomic_write_text(path, text)


def _atomic_chunks(path: Path, chunks: Sequence["RefinedChunk"]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(
                [chunk.to_payload_dict() for chunk in chunks],
                handle, ensure_ascii=False, separators=(",", ":"))
            handle.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _resolve_path(raw: str | Path, *, base: Path = PROJECT_ROOT) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _model_slug(model: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(model or "").strip().lower())
    slug = slug.strip("-")
    return slug or "model"


def _collection_for_model(model: str) -> str:
    """A model-scoped Qdrant collection name.

    The store path is already model-scoped; the collection name is too so a
    later live install can coexist with the legacy ``persona_memory``
    bge-m3 collection rather than replacing it.
    """
    slug = _model_slug(model)
    if "nemotron" in slug:
        return "persona_memory_nemotron"
    if "nomic" in slug:
        return "persona_memory_nomic"
    return f"persona_memory_{slug[:40].strip('-')}"


# ---------------------------------------------------------------------------
# .env loading (explicit, non-interactive safe)
# ---------------------------------------------------------------------------


def parse_env_file(path: Path) -> Dict[str, str]:
    """Parse KEY=VALUE lines from a .env file without executing it."""
    parsed: Dict[str, str] = {}
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return parsed
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] \
                and value[0] in ("'", '"'):
            value = value[1:-1]
        parsed[key] = value
    return parsed


def load_env_file(path: Path) -> List[str]:
    """Load .env values into os.environ; existing non-empty env wins.

    Returns the names of keys that were (re)loaded — never their values.
    """
    values = parse_env_file(path)
    loaded: List[str] = []
    for key, value in values.items():
        current = os.environ.get(key)
        if current is None or not str(current).strip():
            os.environ[key] = value
            loaded.append(key)
    return loaded


# ---------------------------------------------------------------------------
# FORTH embeddings HTTP client
# ---------------------------------------------------------------------------


class ForthEmbeddingError(RuntimeError):
    """An embedding request failed or returned an invalid response."""


class ForthEmbeddingClient:
    """Batched, resumable-safe HTTP client for the FORTH embed endpoint."""

    def __init__(
        self,
        *,
        endpoint: str,
        model: str,
        token: str,
        batch_size: int = 32,
        timeout: float = 60.0,
        max_retries: int = 5,
        retry_base_seconds: float = 1.0,
        workers: int = 1,
        user_agent: str = "talos-forth-rag-rebuild/1.0",
    ) -> None:
        token = (token or "").strip()
        if not token:
            raise ForthEmbeddingError(
                f"embedding token is empty; set {DEFAULT_TOKEN_ENV}")
        self.endpoint = endpoint
        self.model = model
        self._token = token
        self.batch_size = max(1, int(batch_size))
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.retry_base_seconds = max(0.0, float(retry_base_seconds))
        self.workers = max(1, int(workers))
        self.user_agent = user_agent
        self.vector_dim: Optional[int] = None
        self._lock = threading.Lock()
        self.stats: Dict[str, int] = {
            "requests": 0,
            "texts": 0,
            "retries": 0,
            "failed_attempts": 0,
            "batches": 0,
        }

    def _auth_header(self) -> Tuple[str, str]:
        spec = os.environ.get(DEFAULT_AUTH_HEADER_ENV, "").strip()
        if spec:
            if ":" in spec:
                name, _, value = spec.partition(":")
                name = name.strip()
                value = value.strip()
                if "{token}" in value:
                    value = value.replace("{token}", self._token)
                elif name.lower() == "authorization" and (
                        not value or value.lower() in ("bearer", "token")):
                    value = f"Bearer {self._token}"
                elif not value:
                    value = self._token
                if name:
                    return name, value
            else:
                value = (f"Bearer {self._token}"
                         if spec.lower() == "authorization" else self._token)
                return spec, value
        return "Authorization", f"Bearer {self._token}"

    @staticmethod
    def _retry_after(headers: Mapping[str, str]) -> Optional[float]:
        for key, value in headers.items():
            if key.lower() == "retry-after":
                try:
                    return max(0.0, min(float(value), 30.0))
                except (TypeError, ValueError):
                    return None
        return None

    def _post(self, texts: Sequence[str]) -> Tuple[int, str, Dict[str, str]]:
        payload = {"model": self.model, "texts": list(texts)}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        header_name, header_value = self._auth_header()
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={
                "Authorization" if header_name.lower() == "authorization"
                else header_name: header_value,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": self.user_agent,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                    request, timeout=self.timeout) as response:
                return (int(response.status),
                        response.read().decode("utf-8", errors="replace"),
                        dict(response.headers))
        except urllib.error.HTTPError as exc:
            try:
                text = exc.read().decode("utf-8", errors="replace")
            except Exception:
                text = ""
            return int(exc.code), text, dict(exc.headers or {})

    @staticmethod
    def _parse_vectors(data: Any, expected: int) -> List[List[float]]:
        raw: Any = None
        if isinstance(data, dict):
            for key in ("vectors", "embeddings", "data", "result", "results"):
                if key in data:
                    raw = data[key]
                    break
        elif isinstance(data, list):
            raw = data
        if isinstance(raw, list) and raw and isinstance(raw[0], dict):
            extracted: List[Any] = []
            for item in raw:
                if not isinstance(item, dict):
                    extracted = []
                    break
                if "vector" in item:
                    extracted.append(item["vector"])
                elif "embedding" in item:
                    extracted.append(item["embedding"])
                elif "values" in item:
                    extracted.append(item["values"])
                else:
                    extracted = []
                    break
            raw = extracted
        if not isinstance(raw, list) or len(raw) != expected:
            raise ForthEmbeddingError(
                "embedding endpoint returned an unexpected shape "
                f"(expected {expected} vectors)")
        vectors: List[List[float]] = []
        for vector in raw:
            if not isinstance(vector, (list, tuple)) or not vector:
                raise ForthEmbeddingError(
                    "embedding endpoint returned an empty or invalid vector")
            try:
                numbers = [float(value) for value in vector]
            except (TypeError, ValueError) as exc:
                raise ForthEmbeddingError(
                    "embedding vector contains non-numeric values") from exc
            if not all(math.isfinite(value) for value in numbers):
                raise ForthEmbeddingError(
                    "embedding vector contains non-finite values")
            vectors.append(numbers)
        dims = {len(vector) for vector in vectors}
        if len(dims) != 1:
            raise ForthEmbeddingError(
                "embedding endpoint returned inconsistent dimensions")
        return vectors

    def _record_dim(self, dim: int) -> None:
        with self._lock:
            if self.vector_dim is None:
                self.vector_dim = dim
            elif self.vector_dim != dim:
                raise ForthEmbeddingError(
                    f"embedding dimension changed from {self.vector_dim} "
                    f"to {dim}")

    def _request_batch(self, texts: Sequence[str]) -> List[List[float]]:
        last_error = "no attempt made"
        sanitized = [str(text) for text in texts]

        def backoff(attempt: int, wait: Optional[float] = None) -> None:
            with self._lock:
                self.stats["retries"] += 1
            if wait is None:
                wait = min(
                    self.retry_base_seconds * (2 ** attempt), 30.0)
            if wait > 0:
                time.sleep(wait)

        for attempt in range(self.max_retries + 1):
            try:
                status, body, headers = self._post(sanitized)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = f"network error: {type(exc).__name__}"
                with self._lock:
                    self.stats["failed_attempts"] += 1
                if attempt >= self.max_retries:
                    raise ForthEmbeddingError(
                        f"embedding endpoint failed after "
                        f"{attempt + 1} attempts: {last_error}") from exc
                backoff(attempt, self._retry_after({}))
                continue
            if status == 200:
                try:
                    data = json.loads(body)
                except ValueError as exc:
                    raise ForthEmbeddingError(
                        "embedding endpoint returned invalid JSON") from exc
                vectors = self._parse_vectors(data, len(sanitized))
                self._record_dim(len(vectors[0]))
                with self._lock:
                    self.stats["requests"] += 1
                    self.stats["texts"] += len(sanitized)
                return vectors
            if status in (401, 403, 400, 404):
                raise ForthEmbeddingError(
                    f"embedding endpoint HTTP {status}: {body[:300]}")
            if status == 429 or status == 408 or 500 <= status < 600:
                last_error = f"HTTP {status}: {body[:300]}"
                with self._lock:
                    self.stats["failed_attempts"] += 1
                if attempt >= self.max_retries:
                    raise ForthEmbeddingError(
                        f"embedding endpoint HTTP {status} after "
                        f"{attempt + 1} attempts: {body[:300]}")
                backoff(attempt, self._retry_after(headers))
                continue
            raise ForthEmbeddingError(
                f"embedding endpoint HTTP {status}: {body[:300]}")
        raise ForthEmbeddingError(
            f"embedding endpoint request failed: {last_error}")

    def embed_texts(
        self,
        texts: Sequence[str],
        progress: Optional[Any] = None,
    ) -> List[List[float]]:
        values = [str(text) for text in texts]
        if not values:
            return []
        batches = [
            values[offset:offset + self.batch_size]
            for offset in range(0, len(values), self.batch_size)
        ]
        total_batches = len(batches)
        total_texts = len(values)
        with self._lock:
            self.stats["batches"] += total_batches
        started = time.perf_counter()

        def report(done_batches: int, done_texts: int) -> None:
            if progress is not None:
                try:
                    progress(
                        done_batches, total_batches, done_texts, total_texts,
                        time.perf_counter() - started)
                except Exception:  # noqa: BLE001 — logging must never fail
                    pass

        if self.workers > 1 and len(batches) > 1:
            results: List[Optional[List[List[float]]]] = [None] * len(batches)
            done_texts = 0
            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(self.workers, len(batches))) as pool:
                future_map = {
                    pool.submit(self._request_batch, batch): index
                    for index, batch in enumerate(batches)
                }
                done_batches = 0
                for future in concurrent.futures.as_completed(future_map):
                    index = future_map[future]
                    result = future.result()
                    results[index] = result
                    done_batches += 1
                    done_texts += len(result)
                    report(done_batches, done_texts)
            flat: List[List[float]] = []
            for result in results:
                if result is None:
                    raise ForthEmbeddingError(
                        "embedding worker returned no result")
                flat.extend(result)
            return flat
        flat = []
        done_texts = 0
        for index, batch in enumerate(batches, start=1):
            result = self._request_batch(batch)
            flat.extend(result)
            done_texts += len(result)
            report(index, done_texts)
        return flat


# ---------------------------------------------------------------------------
# Procedural cleaning
# ---------------------------------------------------------------------------

#: Accent variants for Greek vowels; lets one plain lowercase phrase match
#: its accented surface forms without touching the source text.
_ACCENT_CLASSES = {
    "α": "[αά]",
    "ε": "[εέ]",
    "η": "[ηή]",
    "ι": "[ιίϊΐ]",
    "ο": "[οό]",
    "υ": "[υύϋΰ]",
    "ω": "[ωώ]",
    "σ": "[σς]",
}


def _flexible_pattern(phrase: str) -> str:
    parts: List[str] = []
    for char in phrase:
        if char.isspace():
            # Allow a comma/ano-teleia between formula words, e.g.
            # "Ευχαριστώ, κύριε Πρόεδρε" and "κύριε, Πρόεδρε".
            parts.append(r"(?:\s+|[,;·]\s*)")
        elif char in _ACCENT_CLASSES:
            parts.append(_ACCENT_CLASSES[char])
        else:
            parts.append(re.escape(char))
    return "".join(parts)


def _phrase_patterns(phrases: Sequence[str]) -> List[re.Pattern[str]]:
    return [re.compile(
        _flexible_pattern(phrase), re.IGNORECASE | re.UNICODE)
        for phrase in sorted(set(phrases), key=len, reverse=True)]


#: Chair/address/thanks formulas stripped from the text before chunking.
_PROCEDURAL_PHRASES = (
    "ευχαριστω κυριε προεδρε",
    "ευχαριστω πολυ κυριε προεδρε",
    "ευχαριστω παρα πολυ κυριε προεδρε",
    "σας ευχαριστω κυριε προεδρε",
    "σας ευχαριστω πολυ κυριε προεδρε",
    "ευχαριστω κυρια προεδρε",
    "ευχαριστω πολυ κυρια προεδρε",
    "σας ευχαριστω κυρια προεδρε",
    "κυριε προεδρε",
    "κυρια προεδρε",
    "κ. προεδρε",
    "κυριε υπουργε",
    "κυρια υπουργε",
    "κυριε πρωθυπουργε",
    "κυρια πρωθυπουργε",
    "κυριε επιτροπε",
    "κυρια επιτροπε",
    "κυριε εκπροσωπε",
    "κυρια εκπροσωπε",
    "κυριες και κυριοι συναδελφοι",
    "κυριοι και κυριες συναδελφοι",
    "κυριοι συναδελφοι",
    "κυριες συναδελφοι",
    "αγαπητοι συναδελφοι",
    "αγαπητοι κυριοι",
    "αγαπητες κυριες",
    "αξιοτιμοι συναδελφοι",
    "αξιοτιμες κυριες",
    "αξιοτιμοι κυριοι",
    "κυριες και κυριοι βουλευτες",
    "κυριοι και κυριες βουλευτες",
    "κυριοι βουλευτες",
    "κυριες βουλευτες",
)
_PROCEDURAL_ANY_RE = re.compile(
    "|".join(
        _flexible_pattern(phrase)
        for phrase in sorted(_PROCEDURAL_PHRASES, key=len, reverse=True)),
    re.IGNORECASE | re.UNICODE)

#: Parenthetical stage/editorial notes removed whole.  Matching is done on
#: an accent-folded version so accented and PDF-stripped variants agree.
_PAREN_HINTS = (
    "στο σημειο αυτο",
    "κουδουνι ληξεως",
    "κουδουνι ληξης",
    "χειροκροτ",
    "θορυβ",
    "γελια",
    "ανακοινων",
    "προεδρικη εδρα",
    "ψηφοφορ",
    "διακοπ",
    "επικροτ",
    "αποδοκιμασ",
    "κωδων",
    "ενταση",
    "συνομιλιες",
    "μουρμουρητα",
    "αποχωρ",
    "προσελευση",
    "σηκωνονται",
    "εγερση",
    "κτυπαει",
    "χτυπαει",
    "αλλαγη σελιδας",
)
_EDITORIAL_SENTENCE_HINTS = (
    "κουδουνι ληξεως",
    "κουδουνι ληξης",
    "στο σημειο αυτο",
)
#: Whole-sentence formulaic acknowledgements/floor notes that carry no
#: policy content and otherwise survive as 2-4 word chunks.
_STANDALONE_PROCEDURAL_RE = re.compile(
    r"^(?:"
    r"(?:σας\s+)?ευχαριστ(?:ω|ουμε)(?:\s+(?:πολυ|παρα\s+πολυ))?"
    r"|(?:το\s+|την\s+)?καταθετ(?:ω|ουμε)\s+(?:στα|στη|για\s+τα)\s+πρακτικα"
    r"|(?:σας\s+)?παρακαλω"
    r")[.!;·]?$",
    re.IGNORECASE | re.UNICODE)
_CAPTION_BRACKET_RE = re.compile(
    r"\[(?:\s*|\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?|"
    r"music|applause|laughter|noise|inaudible|unintelligible|crosstalk|"
    r"silence|sighs|cheering|μουσικ[ήη]|χειροκροτ[ήη]ματα|"
    r"γ[έε]λια|θ[όο]ρυβος|δεν\s+ακο[ύυ]γεται|ακαταν[όο]ητο|"
    r"\.{2,}|…+|\?+|x+|\*+)\s*\]",
    re.IGNORECASE | re.UNICODE)
_PAGE_FURNITURE_RES = (
    re.compile(r"\bΑΛΛΑΓΗ\s+ΣΕΛΙΔΑΣ\b", re.IGNORECASE | re.UNICODE),
    re.compile(
        r"\bΠΡΑΚΤΙΚΑ\s+ΒΟΥΛΗΣ(?:\s*\(ΟΛΟΜΕΛΕΙΑ\))?",
        re.IGNORECASE | re.UNICODE),
)
_CONTROL_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")


def _fold_ascii(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", str(text or "").casefold())
    stripped = "".join(
        char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", stripped).strip()


def _remove_editorial_parentheticals(text: str) -> str:
    output: List[str] = []
    index = 0
    length = len(text)
    while index < length:
        if text[index] == "(":
            depth = 1
            end = index + 1
            while end < length and depth:
                if text[end] == "(":
                    depth += 1
                elif text[end] == ")":
                    depth -= 1
                end += 1
            inner = text[index:end]
            folded = _fold_ascii(inner)
            if not folded or any(hint in folded for hint in _PAREN_HINTS):
                output.append(" ")
                index = end
                continue
        output.append(text[index])
        index += 1
    return "".join(output)


def _remove_editorial_sentences(text: str) -> str:
    sentences = split_sentences(text)
    if not sentences:
        return text
    kept: List[str] = []
    for sentence in sentences:
        folded = _fold_ascii(sentence)
        if _STANDALONE_PROCEDURAL_RE.match(folded):
            continue
        if any(hint in folded for hint in _EDITORIAL_SENTENCE_HINTS):
            if ("κουδουνι" in folded
                    or folded.startswith("στο σημειο αυτο")):
                continue
        kept.append(sentence)
    return " ".join(kept)


def _tidy_cleaned_text(text: str) -> str:
    text = _WHITESPACE_RE.sub(" ", text).strip()
    text = re.sub(r"\s+([,.;:!?·])", r"\1", text)
    text = re.sub(r"([,;·])\s*(?:[,;·]\s*)+", r"\1", text)
    text = re.sub(r"^[\s,.;:·!?\-–—]+", "", text).strip()
    text = _WHITESPACE_RE.sub(" ", text)
    return text


def _starts_with_removable_prefix(text: str) -> bool:
    """True when cleaning will strip a leading formula/acknowledgement."""
    stripped = str(text or "").lstrip()
    if not stripped:
        return False
    if _PROCEDURAL_ANY_RE.match(stripped):
        return True
    sentences = split_sentences(stripped)
    if sentences and _STANDALONE_PROCEDURAL_RE.match(
            _fold_ascii(sentences[0])):
        return True
    if stripped.startswith("("):
        depth = 1
        end = 1
        while end < len(stripped) and depth:
            if stripped[end] == "(":
                depth += 1
            elif stripped[end] == ")":
                depth -= 1
            end += 1
        folded = _fold_ascii(stripped[:end])
        if not folded or any(hint in folded for hint in _PAREN_HINTS):
            return True
    return False


def clean_procedural_text(text: str) -> str:
    """Remove procedural formulas/artifacts while preserving Greek text.

    Diacritics and punctuation are left untouched; only matched formulas,
    editorial parentheticals, furniture and caption/ASR markers are removed.
    """
    value = str(text or "")
    value = value.replace("\u00a0", " ").replace("\u00ad", "")
    value = _CONTROL_RE.sub("", value)
    value = value.replace("♪", "").replace("♫", "")
    value = re.sub(r">>+", " ", value)

    # Detect whether a leading procedural formula is present so we can
    # restore sentence capitalisation after removing it.
    removed_leading = _starts_with_removable_prefix(value)

    value = _remove_editorial_parentheticals(value)
    value = _CAPTION_BRACKET_RE.sub(" ", value)
    value = _INLINE_ID_RE.sub(" ", value)
    for pattern in _PAGE_FURNITURE_RES:
        value = pattern.sub(" ", value)
    value = _PROCEDURAL_ANY_RE.sub(" ", value)
    value = _remove_editorial_sentences(value)
    value = _tidy_cleaned_text(value)
    if removed_leading and value and value[0].islower():
        value = value[0].upper() + value[1:]
    return value


# ---------------------------------------------------------------------------
# Metadata normalisation and party enrichment
# ---------------------------------------------------------------------------


def _sitting_date(metadata: Mapping[str, Any], chunk_id: str) -> str:
    for key in ("sitting_date", "session_date", "date"):
        raw = str(metadata.get(key) or "").strip()
        if not raw:
            continue
        match = re.match(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})", raw)
        if match:
            return f"{int(match.group(1)):04d}-{int(match.group(2)):02d}-" \
                   f"{int(match.group(3)):02d}"
    match = _DATE_PREFIX_RE.match(str(chunk_id or ""))
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    return ""


def _session_key(metadata: Mapping[str, Any], chunk_id: str) -> str:
    match = _SESSION_KEY_RE.match(str(chunk_id or ""))
    if match:
        return match.group(1)
    raw = str(metadata.get("session_key") or "").strip()
    if raw:
        return raw
    raw = str(metadata.get("session_id") or "").strip()
    if raw:
        return raw
    return str(metadata.get("topic") or chunk_id)


def _member_name(metadata: Mapping[str, Any], agent_id: str) -> str:
    for key in ("member_name", "speaker_name", "display_name"):
        value = str(metadata.get(key) or "").strip()
        if value:
            return value
    return agent_id


def _load_party_affiliations(
        path: Optional[Path]) -> Dict[str, List[Dict[str, str]]]:
    if path is None or not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    authors = payload.get("authors") if isinstance(payload, dict) else None
    if not isinstance(authors, dict):
        return {}
    result: Dict[str, List[Dict[str, str]]] = {}
    for author_id, entry in authors.items():
        if not isinstance(entry, dict):
            continue
        intervals = entry.get("intervals") or []
        if isinstance(intervals, list):
            result[str(author_id)] = [
                interval for interval in intervals
                if isinstance(interval, dict)
            ]
    return result


def _lookup_party(
    metadata: Mapping[str, Any],
    sitting_date: str,
    parties: Mapping[str, List[Dict[str, str]]],
) -> str:
    for key in ("political_party", "speaker_party"):
        value = str(metadata.get(key) or "").strip()
        if value:
            source_value = value
            break
    else:
        source_value = ""
    author_id = ""
    for key in ("canonical_author_id", "source_author_id", "speaker_id"):
        value = str(metadata.get(key) or "").strip()
        if value:
            author_id = value
            break
    if author_id and sitting_date and author_id in parties:
        for interval in parties[author_id]:
            start = str(interval.get("from") or "")
            end = str(interval.get("to") or "")
            party = str(interval.get("party") or "").strip()
            if party and start and end and start <= sitting_date <= end:
                return party
    return source_value


def _embedding_prefix(
    member_name: str, political_party: str, sitting_date: str,
) -> str:
    return (
        f"[Speaker: {member_name} | Party: {political_party} | "
        f"Date: {sitting_date}] ")


# ---------------------------------------------------------------------------
# Refined chunks
# ---------------------------------------------------------------------------


@dataclass
class RefinedChunk:
    chunk_id: str
    agent_id: str
    topic: str
    stance: str
    text: str
    metadata: Dict[str, Any]
    embedding_prefix: str = ""
    #: True only when the passage starts in the middle of a word/sentence
    #: (character cut); lowercase starts after Greek ano teleia are not
    #: mid-word starts and are intentionally preserved.
    mid_word_start: bool = False

    @property
    def embed_text(self) -> str:
        if self.embedding_prefix:
            return f"{self.embedding_prefix}{self.text}"
        return self.text

    def to_payload_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "agent_id": self.agent_id,
            "topic": self.topic,
            "stance": self.stance,
            "text": self.text,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class ChunkerParams:
    target_words: int = DEFAULT_TARGET
    overlap_words: int = DEFAULT_OVERLAP
    min_words: int = DEFAULT_MIN
    max_words: int = DEFAULT_MAX

    def as_dict(self) -> Dict[str, Any]:
        return {
            "target_words": self.target_words,
            "overlap_words": self.overlap_words,
            "min_words": self.min_words,
            "max_words": self.max_words,
            "unit": "words",
            "target_band": "120-180",
            "sentence_boundary": r"(?<=[.!;·?])\s+",
            "overlap_style": "sentence-aligned trailing sentences",
            "sub_chunk_id_format": "{base_chunk_id}-sNN",
            "context_prefix_format": (
                "[Speaker: {member_name} | Party: {political_party} | "
                "Date: {sitting_date}] "),
            "context_prefix_stored_in_text": False,
            "procedural_cleaning": True,
        }


def refine_chunks(
    agent_id: str,
    source_chunks: Sequence[Mapping[str, Any]],
    *,
    params: ChunkerParams,
    parties: Optional[Mapping[str, List[Dict[str, str]]]] = None,
) -> Tuple[List[RefinedChunk], Dict[str, Any]]:
    """Apply procedural cleaning and refined chunking to one persona."""
    stats: Dict[str, Any] = {
        "source_chunks": len(source_chunks),
        "skipped_empty_after_clean": 0,
        "repaired_leading_fragments": 0,
        "parents_rechunked": 0,
        "refined_chunks": 0,
        "party_resolved_chunks": 0,
    }
    refined: List[RefinedChunk] = []
    seen_parents: set[str] = set()
    seen_chunk_ids: set[str] = set()
    parties_map = parties or {}

    for index, raw in enumerate(source_chunks, start=1):
        try:
            parent = MemoryChunk.model_validate(raw)
        except Exception as exc:  # noqa: BLE001 — report the offending record
            raise ValueError(
                f"{agent_id}: source chunk #{index} is invalid: {exc}") \
                from exc
        if parent.agent_id != agent_id:
            raise ValueError(
                f"{agent_id}: source chunk {parent.chunk_id!r} belongs to "
                f"{parent.agent_id!r}")
        if parent.chunk_id in seen_parents:
            raise ValueError(
                f"{agent_id}: duplicate parent chunk_id "
                f"{parent.chunk_id!r}")
        seen_parents.add(parent.chunk_id)

        metadata = {
            key: value for key, value in dict(parent.metadata).items()
            if key not in _RESERVED_METADATA_KEYS
        }
        sitting_date = _sitting_date(metadata, parent.chunk_id)
        session_key = _session_key(metadata, parent.chunk_id)
        member_name = _member_name(metadata, agent_id)
        political_party = _lookup_party(metadata, sitting_date, parties_map)
        prefix = _embedding_prefix(
            member_name, political_party, sitting_date)

        # Existing prefixes/inline ids are removed; source payloads normally
        # have neither, but this keeps re-runs idempotent.
        _existing_prefix, body = split_context_prefix(parent.text)
        repair = repair_leading_text(body)
        if repair.changed:
            stats["repaired_leading_fragments"] += 1
        cleaned = clean_procedural_text(repair.body)
        # Cleaning can expose a continuation that was hidden behind an
        # ellipsis/comma (e.g. "...θα επιτευχθεί..." or ", προκειμένου...")
        # or a removed opening formula; repair that boundary too.
        post_repair = repair_leading_text(cleaned)
        if post_repair.changed:
            stats["repaired_leading_fragments"] += 1
        cleaned = post_repair.body
        if not cleaned:
            stats["skipped_empty_after_clean"] += 1
            continue

        pieces = chunk_text(
            cleaned,
            target_words=params.target_words,
            overlap_words=params.overlap_words,
            min_words=params.min_words,
            max_words=params.max_words,
        )
        if not pieces:
            stats["skipped_empty_after_clean"] += 1
            continue
        stats["parents_rechunked"] += 1

        base_metadata = dict(metadata)
        if sitting_date:
            base_metadata["sitting_date"] = sitting_date
        if session_key:
            base_metadata["session_key"] = session_key
        base_metadata["member_name"] = member_name
        base_metadata["political_party"] = political_party
        base_metadata["topic"] = parent.topic
        base_metadata["word_count"] = len(parent.text.split())
        base_metadata["embedding_prefix"] = prefix

        for sub_index, piece in enumerate(pieces, start=1):
            chunk_id = sub_chunk_id(parent.chunk_id, sub_index)
            if not _CITATION_ID_RE.fullmatch(chunk_id):
                raise ValueError(
                    f"{agent_id}: generated uncitable chunk_id {chunk_id!r}")
            if chunk_id in seen_chunk_ids:
                raise ValueError(
                    f"{agent_id}: generated duplicate chunk_id {chunk_id!r}")
            seen_chunk_ids.add(chunk_id)
            position = cleaned.find(piece.text)
            if position > 0:
                mid_word_start = cleaned[position - 1].isalnum()
            elif position == 0:
                mid_word_start = starts_mid_word(piece.text)
            else:
                mid_word_start = starts_mid_word(piece.text)
            chunk_metadata = dict(base_metadata)
            chunk_metadata.update({
                "parent_chunk_id": parent.chunk_id,
                "sub_chunk_index": sub_index,
                "sub_chunk_count": len(pieces),
                "word_count": piece.word_count,
                "indexed_word_count": len(prefix.split()) + piece.word_count,
                "chunk_method": CHUNK_METHOD,
                "target_words": params.target_words,
                "overlap_words": params.overlap_words,
                "min_words": params.min_words,
                "max_words": params.max_words,
            })
            if political_party:
                stats["party_resolved_chunks"] += 1
            refined.append(RefinedChunk(
                chunk_id=chunk_id,
                agent_id=agent_id,
                topic=parent.topic,
                stance=parent.stance,
                text=piece.text,
                metadata=chunk_metadata,
                embedding_prefix=prefix,
                mid_word_start=mid_word_start,
            ))
    stats["refined_chunks"] = len(refined)
    return refined, stats


# ---------------------------------------------------------------------------
# Audits
# ---------------------------------------------------------------------------


def _percentile(values: Sequence[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1,
                max(0, int(round((len(ordered) - 1) * fraction))))
    return int(ordered[index])


def audit_chunks(
    chunks: Sequence[RefinedChunk], *,
    params: ChunkerParams,
) -> Dict[str, Any]:
    words = [len(chunk.text.split()) for chunk in chunks]
    texts = [chunk.text for chunk in chunks]
    mid_word = [chunk.chunk_id for chunk in chunks
                if getattr(chunk, "mid_word_start", False)]
    lowercase_starts = sum(1 for text in texts if text[:1].islower())
    inline_ids = sum(len(_INLINE_ID_RE.findall(text)) for text in texts)
    prefix_leaks = sum(
        1 for text in texts
        if text.lstrip().startswith("[Speaker:"))
    blank_texts = sum(1 for text in texts if not text.strip())
    session_missing = sum(
        1 for chunk in chunks
        if not str(chunk.metadata.get("session_key") or "").strip())
    duplicate_ids = len(chunks) - len({chunk.chunk_id for chunk in chunks})
    over_max = sum(1 for word in words if word > params.max_words)
    over_800 = sum(1 for word in words if word > 800)
    under_min = sum(1 for word in words if word < params.min_words)
    buckets = {
        "under_40": sum(1 for word in words if word < 40),
        "40_to_120": sum(1 for word in words if 40 <= word < 120),
        "120_to_180": sum(1 for word in words if 120 <= word <= 180),
        "181_to_200": sum(1 for word in words if 181 <= word <= 200),
        "over_200": sum(1 for word in words if word > 200),
        "over_800": over_800,
    }
    audit: Dict[str, Any] = {
        "chunk_count": len(chunks),
        "word_count": {
            "min": min(words) if words else 0,
            "p25": _percentile(words, 0.25),
            "median": _percentile(words, 0.50),
            "p75": _percentile(words, 0.75),
            "p90": _percentile(words, 0.90),
            "max": max(words) if words else 0,
            "mean": round(sum(words) / len(words), 2) if words else 0.0,
            "buckets": buckets,
        },
        "mid_word_start_count": len(mid_word),
        "mid_word_start_samples": mid_word[:10],
        "lowercase_clause_start_count": lowercase_starts,
        "inline_id_count": inline_ids,
        "context_prefix_in_text_count": prefix_leaks,
        "blank_text_count": blank_texts,
        "missing_session_key_count": session_missing,
        "duplicate_chunk_id_count": duplicate_ids,
        "over_max_words_count": over_max,
        "over_800_words_count": over_800,
        "under_min_words_count": under_min,
        "errors": (
            len(mid_word) + inline_ids + prefix_leaks + blank_texts
            + session_missing + duplicate_ids + over_max),
    }
    return audit


def _merge_audits(target: Dict[str, Any], audit: Dict[str, Any]) -> None:
    """Accumulate one agent's audit into the run-level audit."""
    if "chunk_count" not in target:
        target.update({
            "chunk_count": 0,
            "word_count": {},
            "mid_word_start_count": 0,
            "mid_word_start_samples": [],
            "lowercase_clause_start_count": 0,
            "inline_id_count": 0,
            "context_prefix_in_text_count": 0,
            "blank_text_count": 0,
            "missing_session_key_count": 0,
            "duplicate_chunk_id_count": 0,
            "over_max_words_count": 0,
            "over_800_words_count": 0,
            "under_min_words_count": 0,
            "errors": 0,
            "_all_words": [],
        })
    target["chunk_count"] += int(audit.get("chunk_count") or 0)
    target["mid_word_start_count"] += int(
        audit.get("mid_word_start_count") or 0)
    samples = target["mid_word_start_samples"]
    for sample in audit.get("mid_word_start_samples") or []:
        if len(samples) < 20:
            samples.append(sample)
    for key in (
        "lowercase_clause_start_count",
        "inline_id_count", "context_prefix_in_text_count",
        "blank_text_count", "missing_session_key_count",
        "duplicate_chunk_id_count", "over_max_words_count",
        "over_800_words_count", "under_min_words_count", "errors",
    ):
        target[key] = int(target.get(key) or 0) + int(audit.get(key) or 0)
    wc = audit.get("word_count") or {}
    buckets = target["word_count"].setdefault("buckets", {})
    for key, value in (wc.get("buckets") or {}).items():
        buckets[key] = int(buckets.get(key) or 0) + int(value or 0)


def _finalize_audit(target: Dict[str, Any],
                    all_words: Sequence[int]) -> Dict[str, Any]:
    words = list(all_words)
    buckets = {
        "under_40": sum(1 for word in words if word < 40),
        "40_to_120": sum(1 for word in words if 40 <= word < 120),
        "120_to_180": sum(1 for word in words if 120 <= word <= 180),
        "181_to_200": sum(1 for word in words if 181 <= word <= 200),
        "over_200": sum(1 for word in words if word > 200),
        "over_800": sum(1 for word in words if word > 800),
    }
    target["word_count"].update({
        "min": min(words) if words else 0,
        "p25": _percentile(words, 0.25),
        "median": _percentile(words, 0.50),
        "p75": _percentile(words, 0.75),
        "p90": _percentile(words, 0.90),
        "max": max(words) if words else 0,
        "mean": round(sum(words) / len(words), 2) if words else 0.0,
        "buckets": buckets,
    })
    target.pop("_all_words", None)
    return target


# ---------------------------------------------------------------------------
# Qdrant writing
# ---------------------------------------------------------------------------


def _store_lock_held(store_path: Path) -> bool:
    """True when another process holds Qdrant's local writer flock."""
    lock_path = Path(store_path) / ".lock"
    if not lock_path.is_file():
        return False
    try:
        with lock_path.open("a+", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
            finally:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
    except OSError:
        return True
    return False


def _point_id(agent_id: str, chunk_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, f"{agent_id}\x00{chunk_id}"))


def _build_point_payload(chunk: RefinedChunk, point_id: str) -> Dict[str, Any]:
    from llama_index.core.schema import TextNode
    from llama_index.core.vector_stores.utils import node_to_metadata_dict

    metadata = {
        "chunk_id": chunk.chunk_id,
        "agent_id": chunk.agent_id,
        "topic": chunk.topic,
        "stance": chunk.stance,
        **chunk.metadata,
    }
    node = TextNode(
        text=chunk.text, metadata=metadata, id_=point_id)
    node.excluded_embed_metadata_keys = list(metadata)
    node.excluded_llm_metadata_keys = list(metadata)
    payload = node_to_metadata_dict(
        node, remove_text=False, flat_metadata=False)
    # The explicit top-level field is the clean passage; ``_node_content``
    # keeps the same text so PersonaMemoryStore/LlamaIndex can read it too.
    payload["text"] = chunk.text
    return payload


def _local_storage(client: Any, collection: str) -> Any:
    try:
        local = getattr(client, "_client", None)
        collections = getattr(local, "collections", None)
        item = (collections.get(collection)
                if isinstance(collections, dict) else None)
        storage = getattr(item, "storage", None)
        if storage is not None and hasattr(storage, "persist") \
                and hasattr(storage, "storage"):
            return storage
    except Exception:  # noqa: BLE001 — optional local optimization
        return None
    return None


def _persist_buffered(storage: Any, points: Sequence[Any]) -> None:
    import pickle
    import sqlite3

    from qdrant_client._pydantic_compat import construct
    from qdrant_client.http import models as qdrant_models
    from qdrant_client.local.utils import normalize_point_id

    rows = []
    for point in points:
        point_id = normalize_point_id(point.id)
        normalized = construct(
            qdrant_models.PointStruct, id=point_id,
            vector=point.vector, payload=point.payload)
        rows.append((
            storage.encode_key(point_id),
            sqlite3.Binary(pickle.dumps(normalized)),
        ))
    with storage.storage:
        storage.storage.executemany(
            "INSERT OR REPLACE INTO points VALUES (?, ?)", rows)


@contextlib.contextmanager
def _bulk_persist(client: Any, collection: str):
    """Batch Qdrant-local per-point SQLite commits during one upsert."""
    storage = _local_storage(client, collection)
    if storage is None:
        yield
        return
    original = storage.persist
    buffer: List[Any] = []
    storage.persist = buffer.append  # type: ignore[method-assign]
    try:
        yield
    finally:
        storage.persist = original  # type: ignore[method-assign]
        if buffer:
            try:
                _persist_buffered(storage, buffer)
            except Exception:  # noqa: BLE001 — never lose an ingested batch
                for point in buffer:
                    original(point)


def write_agent_store(
    *,
    store_path: Path,
    collection: str,
    chunks: Sequence[RefinedChunk],
    vectors: Sequence[Sequence[float]],
    vector_dim: int,
    upsert_batch_size: int = 256,
) -> Dict[str, Any]:
    """Create a fresh model-scoped embedded Qdrant store for one agent."""
    if len(chunks) != len(vectors):
        raise ValueError(
            f"got {len(vectors)} vectors for {len(chunks)} chunks")
    if not chunks:
        raise ValueError("refusing to create an empty persona store")
    if _store_lock_held(store_path):
        raise RuntimeError(
            f"embedded Qdrant store at {store_path} is locked by another "
            "process (Studio/Uvicorn?); stop it or retry")

    from qdrant_client import QdrantClient, models

    store_path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(store_path))
    try:
        if client.collection_exists(collection):
            client.delete_collection(collection)
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(
                size=int(vector_dim), distance=models.Distance.COSINE),
        )
        points: List[Any] = []
        for chunk, vector in zip(chunks, vectors):
            point_id = _point_id(chunk.agent_id, chunk.chunk_id)
            payload = _build_point_payload(chunk, point_id)
            points.append(models.PointStruct(
                id=point_id, vector=list(vector), payload=payload))
        step = max(1, int(upsert_batch_size))
        for offset in range(0, len(points), step):
            batch = points[offset:offset + step]
            with _bulk_persist(client, collection):
                client.upsert(
                    collection_name=collection, points=batch, wait=True)
        info = client.get_collection(collection)
        stored = int(client.count(
            collection_name=collection, exact=True).count)
        vectors_cfg = info.config.params.vectors
        if isinstance(vectors_cfg, dict):
            vectors_cfg = next(iter(vectors_cfg.values()), None)
        return {
            "exists": True,
            "size": int(getattr(vectors_cfg, "size", 0) or 0),
            "distance": str(getattr(
                getattr(vectors_cfg, "distance", ""), "value",
                getattr(vectors_cfg, "distance", ""))),
            "count": stored,
            "path": str(store_path),
        }
    finally:
        client.close()


def _query_hits(client: Any, **kwargs: Any) -> Any:
    """Use query_points on newer qdrant-client, falling back to search."""
    if hasattr(client, "query_points"):
        response = client.query_points(**kwargs)
        return getattr(response, "points", response)
    return client.search(**kwargs)


def run_smoke_tests(
    *,
    agents: Sequence[str],
    store_paths: Mapping[str, Path],
    collection: str,
    embed_client: ForthEmbeddingClient,
    queries: Sequence[Mapping[str, str]] = DEFAULT_SMOKE_QUERIES,
    top_k: int = 2,
) -> Dict[str, Any]:
    """Run Greek/English retrieval smoke tests on the new Qdrant stores."""
    from qdrant_client import QdrantClient, models

    results: List[Dict[str, Any]] = []
    for agent_id in agents:
        store_path = store_paths[agent_id]
        if not store_path.is_dir() or _store_lock_held(store_path):
            results.append({
                "agent_id": agent_id,
                "ok": False,
                "error": "store missing or locked",
            })
            continue
        client = QdrantClient(path=str(store_path))
        try:
            for query in queries:
                query_text = str(query["query"])
                started = time.perf_counter()
                query_vector = embed_client.embed_texts([query_text])[0]
                embed_ms = (time.perf_counter() - started) * 1000.0
                if embed_client.vector_dim is not None and \
                        len(query_vector) != embed_client.vector_dim:
                    raise ForthEmbeddingError(
                        "query embedding dimension does not match build")
                search_started = time.perf_counter()
                response = _query_hits(
                    client,
                    collection_name=collection,
                    query=query_vector,
                    query_filter=models.Filter(must=[
                        models.FieldCondition(
                            key="agent_id",
                            match=models.MatchValue(value=agent_id))]),
                    limit=top_k,
                    with_payload=True,
                    with_vectors=False,
                )
                search_ms = (time.perf_counter() - search_started) * 1000.0
                hits = []
                for point in response:
                    payload = dict(point.payload or {})
                    text = str(payload.get("text") or "")
                    if not text:
                        content = payload.get("_node_content")
                        if isinstance(content, str):
                            try:
                                text = str(
                                    json.loads(content).get("text") or "")
                            except ValueError:
                                text = ""
                    hit_word_count = payload.get("word_count") or len(
                        text.split())
                    hits.append({
                        "chunk_id": str(payload.get("chunk_id") or ""),
                        "score": round(float(point.score), 6),
                        "word_count": int(hit_word_count or 0),
                        "text_preview": text[:180],
                    })
                entry = {
                    "agent_id": agent_id,
                    "query_id": str(query.get("id") or ""),
                    "language": str(query.get("language") or ""),
                    "query": query_text,
                    "top_k": hits,
                    "embedding_ms": round(embed_ms, 2),
                    "search_ms": round(search_ms, 2),
                    "total_ms": round(embed_ms + search_ms, 2),
                    "ok": bool(hits),
                }
                results.append(entry)
                LOG.info(
                    "[smoke] %s %s q=%r top=%s total=%.1fms",
                    agent_id, entry["query_id"], query_text[:60],
                    [(h["chunk_id"], h["score"], h["word_count"])
                     for h in hits],
                    entry["total_ms"])
        finally:
            client.close()
    return {
        "queries": [dict(query) for query in queries],
        "agents": list(agents),
        "results": results,
        "score_note": (
            "Cosine scores from nvidia/llama-nemotron-embed-1b-v2 or "
            "nomic-ai/nomic-embed-text-v2-moe are not directly comparable "
            "to legacy BAAI/bge-m3 scores; re-calibrate min_score against "
            "these observed scores before switching retrieval."),
    }


# ---------------------------------------------------------------------------
# Selection / CLI
# ---------------------------------------------------------------------------


def _split_ids(raw: str) -> List[str]:
    return [item.strip() for item in (raw or "").split(",") if item.strip()]


def _select_agents(
    args: argparse.Namespace,
    source_files: Mapping[str, Path],
) -> List[str]:
    if getattr(args, "agents_file", ""):
        path = Path(args.agents_file).expanduser()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise ValueError(f"cannot read --agents-file {path}: {exc}") \
                from exc
        selected: List[str] = []
        for line in lines:
            agent_id = line.strip()
            if agent_id and not agent_id.startswith("#") \
                    and agent_id not in selected:
                selected.append(agent_id)
        missing = [agent for agent in selected if agent not in source_files]
        if missing:
            raise ValueError(
                "no persona source for: " + ", ".join(sorted(missing)))
        if not selected:
            raise ValueError(f"--agents-file is empty: {path}")
    elif getattr(args, "agents", ""):
        selected = _split_ids(args.agents)
        missing = [agent for agent in selected if agent not in source_files]
        if missing:
            raise ValueError(
                "no persona source for: " + ", ".join(sorted(missing)))
    elif getattr(args, "limit", 0):
        selected = sorted(source_files)[:max(0, int(args.limit))]
    else:
        selected = sorted(source_files)

    excluded = set(_split_ids(getattr(args, "exclude", "")))
    selected = [agent for agent in selected if agent not in excluded]
    if getattr(args, "limit", 0) and not getattr(args, "agents", "") \
            and not getattr(args, "agents_file", ""):
        selected = selected[:max(0, int(args.limit))]
    if not selected:
        raise ValueError("no agents selected")
    return selected


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rebuild_forth_rag",
        description=(
            "Rebuild Greek Parliament persona RAG with the FORTH embeddings "
            "endpoint and refined sentence-aware proposition chunks."),
    )
    parser.add_argument(
        "--env-file", default=str(DEFAULT_ENV_FILE),
        help=".env file loaded explicitly (default: project .env)")
    parser.add_argument(
        "--endpoint", default=DEFAULT_ENDPOINT,
        help="FORTH embeddings endpoint")
    parser.add_argument(
        "--model", default=FORTH_PRIMARY_MODEL,
        help=(
            "embedding model id (default nvidia/llama-nemotron-embed-1b-v2; "
            "use nomic-ai/nomic-embed-text-v2-moe for the 768-d model)"))
    parser.add_argument(
        "--token-env", default=DEFAULT_TOKEN_ENV,
        help="environment variable holding the bearer token")
    parser.add_argument(
        "--source-root", default=str(DEFAULT_SOURCE_ROOT),
        help="source persona JSON directory")
    parser.add_argument(
        "--out-root", default="",
        help=(
            "model-scoped output root "
            "(default: data/parliament_corpus/personas/rag/<model_slug>)"))
    parser.add_argument(
        "--collection", default="",
        help="Qdrant collection name (default: model-scoped auto)")
    parser.add_argument(
        "--party-affiliations", default=str(DEFAULT_PARTY_PATH),
        help="time-aware party affiliation table (empty string disables)")
    parser.add_argument(
        "--agents", default="",
        help="comma-separated agent ids (default: all source payloads)")
    parser.add_argument(
        "--agents-file", default="",
        help="file with one agent id per line")
    parser.add_argument(
        "--exclude", default="",
        help="comma-separated agent ids to skip")
    parser.add_argument(
        "--limit", type=int, default=0,
        help="limit number of selected agents")
    parser.add_argument(
        "--all-personas", action="store_true",
        help="explicitly select every persona payload (the default)")
    parser.add_argument(
        "--resume", action="store_true", default=True,
        help="skip agents already indexed in rebuild_state.json (default)")
    parser.add_argument(
        "--no-resume", dest="resume", action="store_false",
        help="do not skip completed agents")
    parser.add_argument(
        "--force", action="store_true",
        help="rebuild selected agents even if marked indexed")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="chunk and audit only; no network calls and no persistent writes")
    parser.add_argument(
        "--target-words", type=int, default=DEFAULT_TARGET)
    parser.add_argument(
        "--overlap-words", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument(
        "--min-words", type=int, default=DEFAULT_MIN)
    parser.add_argument(
        "--max-words", type=int, default=DEFAULT_MAX)
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="texts per embedding HTTP request (default 32)")
    parser.add_argument(
        "--workers", type=int, default=1,
        help=(
            "concurrent embedding batch requests per agent (default 1; "
            "the FORTH endpoint serializes requests, so >1 only queues)"))
    parser.add_argument(
        "--timeout", type=float, default=60.0,
        help="HTTP timeout seconds per request")
    parser.add_argument(
        "--max-retries", type=int, default=5,
        help="retries per batch on 429/5xx/timeout")
    parser.add_argument(
        "--retry-base-seconds", type=float, default=1.0)
    parser.add_argument(
        "--upsert-batch-size", type=int, default=256)
    parser.add_argument(
        "--smoke-agents", default="",
        help="comma-separated agents for retrieval smoke tests")
    parser.add_argument(
        "--no-smoke", action="store_true",
        help="skip retrieval smoke tests")
    parser.add_argument(
        "--strict", action="store_true",
        help="exit 1 when any audit error or verification failure occurs")
    parser.add_argument(
        "--quiet", action="store_true",
        help="log warnings/errors only")
    return parser


def _validate_chunker(args: argparse.Namespace) -> ChunkerParams:
    if args.target_words < 1 or args.max_words < 1:
        raise ValueError("target and max words must be positive")
    if args.overlap_words < 0 or args.min_words < 0:
        raise ValueError("overlap and min words must not be negative")
    if args.min_words > args.max_words:
        raise ValueError("min words must not exceed max words")
    if args.overlap_words >= args.target_words:
        raise ValueError("overlap words must be smaller than target words")
    return ChunkerParams(
        target_words=args.target_words,
        overlap_words=args.overlap_words,
        min_words=args.min_words,
        max_words=args.max_words,
    )


def _safe_out_root(
    *,
    out_root: Path,
    source_root: Path,
    bge_baseline: Path = DEFAULT_BGE_BASELINE,
) -> None:
    resolved = out_root.resolve()
    baseline = bge_baseline.resolve()
    source = source_root.resolve()
    if resolved == baseline or baseline in resolved.parents:
        raise ValueError(
            f"refusing to write inside the bge_m3 baseline: {resolved}")
    if resolved == source:
        raise ValueError("out-root must not equal the source payload root")
    live_users = (PROJECT_ROOT / "data" / "users").resolve()
    if resolved == live_users or live_users in resolved.parents:
        raise ValueError(
            "refusing to write into live data/users stores from the staged "
            f"rebuilder: {resolved}")


def _load_source_payloads(path: Path) -> List[Mapping[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"could not read {path}: {exc}") from exc
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"{path} must be a non-empty JSON array")
    return payload


def _within_resume_state(
    state: Mapping[str, Any],
    *,
    model: str,
    collection: str,
    params: ChunkerParams,
    source_root: Path,
    out_root: Path,
) -> bool:
    return (
        state.get("model") == model
        and state.get("collection") == collection
        and state.get("chunker_params") == params.as_dict()
        and str(state.get("source_root") or "") == str(source_root)
        and str(state.get("out_root") or "") == str(out_root)
    )


def _print_dry_run_report(
    *,
    model: str,
    params: ChunkerParams,
    agents: Sequence[str],
    per_agent: Mapping[str, Dict[str, Any]],
    audit: Mapping[str, Any],
) -> None:
    report = {
        "dry_run": True,
        "model": model,
        "chunker_params": params.as_dict(),
        "agents_selected": len(agents),
        "agents": per_agent,
        "audit": audit,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=(logging.WARNING if args.quiet else logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )
    started_run = time.perf_counter()

    env_path = Path(args.env_file).expanduser()
    if not env_path.is_absolute():
        env_path = (PROJECT_ROOT / env_path).resolve()
    loaded_env = load_env_file(env_path)
    token = os.environ.get(args.token_env, "").strip()

    try:
        params = _validate_chunker(args)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2

    source_root = _resolve_path(args.source_root)
    if not source_root.is_dir():
        print(json.dumps({
            "ok": False, "error": f"source root not found: {source_root}"}))
        return 2
    source_files = {path.stem: path for path in source_root.glob("*.json")}
    if not source_files:
        print(json.dumps({
            "ok": False,
            "error": f"no persona payloads under {source_root}"}))
        return 2
    try:
        selected = _select_agents(args, source_files)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2

    model = args.model.strip()
    if not model:
        print(json.dumps({"ok": False, "error": "model must not be blank"}))
        return 2
    slug = _model_slug(model)
    out_root = (_resolve_path(args.out_root) if args.out_root
                else (DEFAULT_OUT_PARENT / slug).resolve())
    collection = (args.collection.strip()
                  if getattr(args, "collection", "") else
                  _collection_for_model(model))
    try:
        _safe_out_root(out_root=out_root, source_root=source_root)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2

    if not args.dry_run and not token:
        print(json.dumps({
            "ok": False,
            "error": (
                f"{args.token_env} is not set (checked environment and "
                f"{env_path}); cannot call the FORTH endpoint"),
        }))
        return 2

    party_path = (Path(args.party_affiliations).expanduser()
                  if args.party_affiliations else None)
    if party_path is not None and not party_path.is_absolute():
        party_path = (PROJECT_ROOT / party_path).resolve()
    parties = _load_party_affiliations(party_path)

    embed_client: Optional[ForthEmbeddingClient] = None
    if not args.dry_run:
        try:
            embed_client = ForthEmbeddingClient(
                endpoint=args.endpoint,
                model=model,
                token=token,
                batch_size=args.batch_size,
                timeout=args.timeout,
                max_retries=args.max_retries,
                retry_base_seconds=args.retry_base_seconds,
                workers=args.workers,
            )
        except ForthEmbeddingError as exc:
            print(json.dumps({"ok": False, "error": str(exc)}))
            return 2

    LOG.info(
        "model=%s endpoint=%s source=%s out=%s collection=%s agents=%d "
        "dry_run=%s env_loaded=%d token_from_env=%s",
        model, args.endpoint, source_root, out_root, collection,
        len(selected), args.dry_run, len(loaded_env),
        "yes" if token else "no")

    state_path = out_root / "rebuild_state.json"
    manifest_path = out_root / "manifest.json"
    personas_dir = out_root / "personas"
    qdrant_root = out_root / "qdrant"

    previous_state: Dict[str, Any] = {}
    if not args.dry_run and state_path.is_file():
        try:
            previous_state = json.loads(
                state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous_state = {}

    state: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "started_at": _utc_now(),
        "updated_at": _utc_now(),
        "model": model,
        "endpoint": args.endpoint,
        "collection": collection,
        "vector_dim": None,
        "chunker_params": params.as_dict(),
        "source_root": str(source_root),
        "out_root": str(out_root),
        "agents": {},
    }
    if previous_state and _within_resume_state(
            previous_state, model=model, collection=collection,
            params=params, source_root=source_root, out_root=out_root):
        state["agents"] = dict(previous_state.get("agents") or {})
        state["vector_dim"] = previous_state.get("vector_dim")

    # ------------------------------------------------------------------
    # Dry-run: chunk and audit only, no network, no persistent writes.
    # ------------------------------------------------------------------
    if args.dry_run:
        per_agent: Dict[str, Dict[str, Any]] = {}
        all_words: List[int] = []
        combined_audit: Dict[str, Any] = {}
        for index, agent_id in enumerate(selected, start=1):
            try:
                source_chunks = _load_source_payloads(source_files[agent_id])
                refined, stats = refine_chunks(
                    agent_id, source_chunks, params=params, parties=parties)
                audit = audit_chunks(refined, params=params)
                all_words.extend(len(c.text.split()) for c in refined)
                _merge_audits(combined_audit, audit)
                per_agent[agent_id] = {
                    "source_chunks": stats["source_chunks"],
                    "refined_chunks": stats["refined_chunks"],
                    "skipped_empty_after_clean":
                        stats["skipped_empty_after_clean"],
                    "repaired_leading_fragments":
                        stats["repaired_leading_fragments"],
                    "audit": audit,
                }
                LOG.info(
                    "[dry-run %d/%d] %s source=%d refined=%d words=%s-%s "
                    "mid_word=%d inline_ids=%d over_max=%d",
                    index, len(selected), agent_id,
                    stats["source_chunks"], stats["refined_chunks"],
                    audit["word_count"]["min"], audit["word_count"]["max"],
                    audit["mid_word_start_count"],
                    audit["inline_id_count"],
                    audit["over_max_words_count"])
            except Exception as exc:  # noqa: BLE001 — report per agent
                per_agent[agent_id] = {
                    "ok": False, "error": f"{type(exc).__name__}: {exc}",
                }
                LOG.exception("[dry-run] %s failed", agent_id)
        final_audit = _finalize_audit(combined_audit, all_words)
        _print_dry_run_report(
            model=model, params=params, agents=selected,
            per_agent=per_agent, audit=final_audit)
        failures = sum(
            1 for item in per_agent.values() if item.get("ok") is False)
        return 1 if failures else 0

    # ------------------------------------------------------------------
    # Real build
    # ------------------------------------------------------------------
    out_root.mkdir(parents=True, exist_ok=True)
    personas_dir.mkdir(parents=True, exist_ok=True)
    qdrant_root.mkdir(parents=True, exist_ok=True)

    assert embed_client is not None
    all_words: List[int] = []
    combined_audit: Dict[str, Any] = {}
    failures = 0
    skipped = 0
    indexed: List[str] = []
    agents_processed = 0
    chunks_embedded_total = 0
    embedding_started = time.perf_counter()

    def _save_state() -> None:
        state["updated_at"] = _utc_now()
        state["vector_dim"] = (
            embed_client.vector_dim or state.get("vector_dim"))
        _atomic_json(state_path, state)

    for index, agent_id in enumerate(selected, start=1):
        prior = state["agents"].get(agent_id) or {}
        payload_path = personas_dir / f"{agent_id}.json"
        store_path = qdrant_root / agent_id
        if (args.resume and not args.force
                and prior.get("status") == "indexed"
                and payload_path.is_file()
                and (store_path / "meta.json").is_file()):
            skipped += 1
            indexed.append(agent_id)
            prior_audit = prior.get("audit")
            if isinstance(prior_audit, dict) and prior_audit.get("chunk_count"):
                _merge_audits(combined_audit, prior_audit)
                try:
                    prior_payload = json.loads(
                        payload_path.read_text(encoding="utf-8"))
                    all_words.extend(
                        len(str(item.get("text") or "").split())
                        for item in prior_payload)
                except (OSError, ValueError):
                    pass
            LOG.info(
                "[%d/%d] %s already indexed; skipping (resume)",
                index, len(selected), agent_id)
            continue

        agent_started = time.perf_counter()
        record: Dict[str, Any] = {
            "agent_id": agent_id,
            "status": "chunking",
            "started_at": _utc_now(),
            "model": model,
            "collection": collection,
        }
        state["agents"][agent_id] = record
        _save_state()
        try:
            source_chunks = _load_source_payloads(source_files[agent_id])
            refined, stats = refine_chunks(
                agent_id, source_chunks, params=params, parties=parties)
            audit = audit_chunks(refined, params=params)
            _merge_audits(combined_audit, audit)
            all_words.extend(len(chunk.text.split()) for chunk in refined)
            _atomic_chunks(payload_path, refined)
            record.update({
                "source_chunks": stats["source_chunks"],
                "refined_chunks": stats["refined_chunks"],
                "skipped_empty_after_clean":
                    stats["skipped_empty_after_clean"],
                "repaired_leading_fragments":
                    stats["repaired_leading_fragments"],
                "payload_path": str(payload_path),
                "store_path": str(store_path),
                "audit": audit,
                "status": "embedding",
            })
            _save_state()

            if not refined:
                raise ValueError(
                    f"{agent_id}: refined chunking produced no chunks")

            embed_texts = [chunk.embed_text for chunk in refined]
            embedding_started_agent = time.perf_counter()
            last_progress = [0.0]

            def _embed_progress(done_batches: int, total_batches: int,
                                done_texts: int, total_texts: int,
                                elapsed: float) -> None:
                now = time.perf_counter()
                if (done_batches < total_batches
                        and now - last_progress[0] < 10.0):
                    return
                last_progress[0] = now
                LOG.info(
                    "[embed] %s batches=%d/%d texts=%d/%d elapsed=%.1fs "
                    "rate=%.1f texts/s",
                    agent_id, done_batches, total_batches, done_texts,
                    total_texts, elapsed,
                    done_texts / max(elapsed, 1e-9))

            vectors = embed_client.embed_texts(
                embed_texts, progress=_embed_progress)
            embedding_elapsed = time.perf_counter() - embedding_started_agent
            if len(vectors) != len(refined):
                raise ForthEmbeddingError(
                    f"{agent_id}: got {len(vectors)} vectors for "
                    f"{len(refined)} chunks")
            dims = {len(vector) for vector in vectors}
            if len(dims) != 1:
                raise ForthEmbeddingError(
                    f"{agent_id}: inconsistent vector dimensions {dims}")
            vector_dim = int(next(iter(dims)))
            chunks_embedded_total += len(refined)
            record.update({
                "status": "writing_qdrant",
                "vector_dim": vector_dim,
                "embedding_elapsed_s": round(embedding_elapsed, 3),
                "chunks_per_sec_embedding": round(
                    len(refined) / max(embedding_elapsed, 1e-9), 2),
            })
            _save_state()

            store_stats = write_agent_store(
                store_path=store_path,
                collection=collection,
                chunks=refined,
                vectors=vectors,
                vector_dim=vector_dim,
                upsert_batch_size=args.upsert_batch_size,
            )
            if store_stats["count"] != len(refined):
                raise RuntimeError(
                    f"{agent_id}: Qdrant stored {store_stats['count']} "
                    f"points, expected {len(refined)}")
            elapsed = time.perf_counter() - agent_started
            record.update({
                "status": "indexed",
                "stored": store_stats["count"],
                "vector_dim": vector_dim,
                "store_stats": store_stats,
                "elapsed_s": round(elapsed, 3),
                "chunks_per_sec": round(
                    len(refined) / max(elapsed, 1e-9), 2),
                "finished_at": _utc_now(),
            })
            indexed.append(agent_id)
            agents_processed += 1
            LOG.info(
                "[%d/%d] %s indexed source=%d refined=%d dim=%d "
                "%.1fs (%.1f chunks/s) audit_errors=%d",
                index, len(selected), agent_id,
                stats["source_chunks"], stats["refined_chunks"], vector_dim,
                elapsed, record["chunks_per_sec"], audit["errors"])
        except Exception as exc:  # noqa: BLE001 — one persona must not stop run
            failures += 1
            record.update({
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_s": round(time.perf_counter() - agent_started, 3),
                "finished_at": _utc_now(),
            })
            LOG.exception("[%d/%d] %s failed", index, len(selected), agent_id)
        _save_state()

    # ------------------------------------------------------------------
    # Retrieval smoke tests
    # ------------------------------------------------------------------
    smoke_agents: List[str] = []
    if getattr(args, "smoke_agents", ""):
        requested = _split_ids(args.smoke_agents)
        smoke_agents = [agent for agent in requested
                        if agent in set(indexed)]
    elif not args.no_smoke:
        ranked = sorted(
            (agent for agent in indexed
             if state["agents"].get(agent, {}).get("refined_chunks")),
            key=lambda agent: (
                -int(state["agents"][agent].get("refined_chunks") or 0),
                agent))
        smoke_agents = ranked[:3]

    smoke_results: Optional[Dict[str, Any]] = None
    if not args.no_smoke and smoke_agents:
        store_paths = {
            agent: qdrant_root / agent for agent in smoke_agents}
        smoke_results = run_smoke_tests(
            agents=smoke_agents,
            store_paths=store_paths,
            collection=collection,
            embed_client=embed_client,
        )
        smoke_results["ok"] = all(
            bool(item.get("ok")) for item in smoke_results["results"])

    total_elapsed = time.perf_counter() - started_run
    audit_summary = _finalize_audit(combined_audit, all_words)
    audit_summary["mid_word_start_method"] = (
        "character-boundary check on refined passages; lowercase clause "
        "starts after Greek ano teleia (·) are legitimate sentence starts "
        "and are counted separately as lowercase_clause_start_count")
    audit_summary["validation_split"] = (
        "not built (session_key preserved per chunk for a future "
        "session-disjoint 80/20 split)")
    # Existing indexed agents skipped on resume still contribute their
    # stored counts; combine all selected indexed agents for the manifest.
    state_indexed = [
        agent for agent in selected
        if (state["agents"].get(agent) or {}).get("status") == "indexed"
    ]
    total_source_chunks = sum(
        int((state["agents"].get(agent) or {}).get("source_chunks") or 0)
        for agent in state_indexed)
    total_refined_chunks = sum(
        int((state["agents"].get(agent) or {}).get("refined_chunks") or 0)
        for agent in state_indexed)
    total_stored = sum(
        int((state["agents"].get(agent) or {}).get("stored") or 0)
        for agent in state_indexed)
    audit_failed_agents = [
        agent for agent in state_indexed
        if int(((state["agents"].get(agent) or {}).get("audit") or {})
               .get("errors") or 0) > 0
    ]
    failed_agents = [
        agent for agent in selected
        if (state["agents"].get(agent) or {}).get("status") == "failed"
    ]

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "model_id": model,
        "model_slug": slug,
        "endpoint": args.endpoint,
        "vector_dim": embed_client.vector_dim or state.get("vector_dim"),
        "collection": collection,
        "token_env": args.token_env,
        "token_loaded": bool(token),
        "env_file": str(env_path),
        "env_keys_loaded": sorted(loaded_env),
        "chunker_params": params.as_dict(),
        "timestamp": _utc_now(),
        "started_at": state.get("started_at"),
        "elapsed_seconds": round(total_elapsed, 3),
        "paths": {
            "source_root": str(source_root),
            "out_root": str(out_root),
            "personas_dir": str(personas_dir),
            "qdrant_root": str(qdrant_root),
            "state_path": str(state_path),
            "bge_m3_baseline_untouched": str(DEFAULT_BGE_BASELINE),
        },
        "totals": {
            "agents_selected": len(selected),
            "agents_indexed": len(state_indexed),
            "agents_indexed_this_run": agents_processed,
            "agents_skipped_resume": skipped,
            "agents_failed": len(failed_agents),
            "agents_audit_failed": len(audit_failed_agents),
            "source_chunks": total_source_chunks,
            "refined_chunks": total_refined_chunks,
            "stored_chunks": total_stored,
            "chunks_embedded_this_run": chunks_embedded_total,
            "chunks_per_sec": round(
                chunks_embedded_total
                / max(total_elapsed, 1e-9), 2),
            "embedding_stats": dict(embed_client.stats),
        },
        "audit": audit_summary,
        "smoke_tests": smoke_results,
        "failed_agents": [
            {"agent_id": agent,
             "error": (state["agents"].get(agent) or {}).get("error", "")}
            for agent in failed_agents
        ],
        "ok": (
            failures == 0
            and len(failed_agents) == 0
            and int(audit_summary.get("errors") or 0) == 0
            and (smoke_results is None or bool(smoke_results.get("ok")))
        ),
    }
    _atomic_json(manifest_path, manifest)
    print(json.dumps({
        "ok": manifest["ok"],
        "manifest": str(manifest_path),
        "state": str(state_path),
        "model_id": model,
        "vector_dim": embed_client.vector_dim,
        "collection": collection,
        "totals": manifest["totals"],
        "audit": {
            key: audit_summary.get(key)
            for key in (
                "chunk_count", "mid_word_start_count", "inline_id_count",
                "context_prefix_in_text_count", "over_max_words_count",
                "over_800_words_count", "errors")
        },
        "smoke_tests": (
            None if smoke_results is None else {
                "agents": smoke_results["agents"],
                "ok": smoke_results.get("ok"),
                "results": [
                    {
                        "agent_id": item.get("agent_id"),
                        "query_id": item.get("query_id"),
                        "top": [
                            (hit["chunk_id"], hit["score"],
                             hit["word_count"])
                            for hit in item.get("top_k") or []
                        ],
                        "total_ms": item.get("total_ms"),
                    }
                    for item in smoke_results.get("results") or []
                ],
            }
        ),
    }, ensure_ascii=False, indent=2, sort_keys=True))

    if failures or failed_agents:
        return 1
    if args.strict and (audit_summary.get("errors")
                        or (smoke_results and not smoke_results.get("ok"))):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
