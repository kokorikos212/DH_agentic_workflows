#!/usr/bin/env python3
"""Harvest Nikos Androulakis's pre-2023-05-10 European Parliament record.

The EP Open Data ``/speeches`` dataset covers only the 9th term and misses
the 8th-term (2014-2019) record.  The CRE verbatim reports *are* indexed for
both terms; each CRE XML carries every intervention with ``ORATEUR MEPID``
and the language actually delivered.  This script:

1. reads the CRE document index from the EP Open Data API,
2. fetches the revised CRE XML for every 8th/9th-term sitting before the
   cutoff (CRE dates are the sitting dates),
3. extracts every intervention by MEP id 125110 (Nikos Androulakis),
4. writes ``raw/nikos_androulakis_europarl.jsonl`` with deterministic ids
   ``epar-YYYYMMDD-<doc_hash>-c<idx>``,
5. windows each speech with the project chunker (160/30/40 words) and the
   required context prefix, embeds it with BAAI/bge-m3 and merges it into the
   isolated cutoff store.

Nothing in the live agent library or on port 7860 is touched.

Examples
--------
    # Test the network/parse path on five CRE sittings.
    venv/bin/python scripts/ingest_europarl_androulakis.py --limit 5 --harvest-only

    # Full harvest + ingest into the cutoff root.
    venv/bin/python scripts/ingest_europarl_androulakis.py

    # Re-ingest the existing raw JSONL without refetching.
    venv/bin/python scripts/ingest_europarl_androulakis.py --ingest-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EP_API = "https://data.europarl.europa.eu/api/v2"
EP_DISTRIBUTION = (
    "https://data.europarl.europa.eu/distribution/reds_iPlCre_Sit")
AGENT_ID = "nikos_androulakis_agent"
EP_PERSON_ID = 125110
EP_TERMS = (8, 9)
DEFAULT_CUTOFF = "2023-05-10"
USER_AGENT = "TalosResearch-dev-1.0"
CRE_RE = re.compile(r"^CRE-(\d+)-(\d{4}-\d{2}-\d{2})$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PARTY_PREFIX_RE = re.compile(
    r"^\s*(?:S&D|PPE|ECR|ALDE|GUE/NGL|Verts/ALE|EFDD|ENF|NI|"
    r"RENEW|ID|THE-LEFT|VERTS-ALE)\s*\)\s*[.,]?\s*", re.IGNORECASE)
WRITTEN_PREFIX_RE = re.compile(
    r"^\s*(?:γραπτώς|written(?:\s+in\s+writing)?)\s*\.?\s*[‒–—-]\s*",
    re.IGNORECASE)
LEADING_DASH_RE = re.compile(r"^\s*[‒–—-]\s*")
WRITTEN_RE = re.compile(
    r"\b(?:γραπτώς|written|in\s+writing)\b", re.IGNORECASE)
EDITORIAL_MARKERS = (
    "στο σημειο αυτο", "καταθετει για τα πρακτικα",
    "βρισκεται στο αρχειο του τμηματοσ", "να μπουν οι σελ",
    "at this point", "submits for the record", "located in the archives",
)


def _normalise(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.casefold())
    without_marks = "".join(
        char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"[^a-zα-ω0-9]+", " ", without_marks).strip()


def _strip_editorial_parentheticals(text: str) -> str:
    output: List[str] = []
    index = 0
    while index < len(text):
        if text[index] == "(":
            depth = 1
            end = index + 1
            while end < len(text) and depth:
                if text[end] == "(":
                    depth += 1
                elif text[end] == ")":
                    depth -= 1
                end += 1
            inner = text[index:end]
            if any(marker in _normalise(inner)
                   for marker in EDITORIAL_MARKERS):
                output.append(" ")
                index = end
                continue
        output.append(text[index])
        index += 1
    return "".join(output)


def clean_speech_text(text: str) -> str:
    """Remove CRE editorial notes and the party/written prefix, keep speech."""
    text = _strip_editorial_parentheticals(text or "")
    text = PARTY_PREFIX_RE.sub("", text, count=1)
    text = WRITTEN_PREFIX_RE.sub("", text, count=1)
    text = LEADING_DASH_RE.sub("", text, count=1)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _request(url: str, *, timeout: int = 90,
             retries: int = 5) -> Tuple[int, bytes]:
    request = urllib.request.Request(
        url, headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/ld+json, application/xml, */*",
        })
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                delay = min(60, 5 * (2 ** attempt))
                print(f"  rate limited; sleeping {delay}s", flush=True)
                time.sleep(delay)
                continue
            return exc.code, exc.read()[:400]
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt == retries - 1:
                return 0, str(exc).encode()
            time.sleep(min(30, 2 ** attempt))
    return 429, b""


def fetch_cre_index(
    out_root: Path, *, cutoff: str, terms: Sequence[int] = EP_TERMS,
) -> List[Dict[str, str]]:
    """Return the base CRE identifiers for *terms* strictly before *cutoff*."""
    documents: Dict[str, Dict[str, str]] = {}
    offset = 0
    while True:
        query = urllib.parse.urlencode({
            "work-type": "CRE_PLENARY",
            "format": "application/ld+json",
            "limit": 100,
            "offset": offset,
        })
        status, body = _request(f"{EP_API}/documents?{query}")
        if status == 204:
            break
        if status != 200:
            raise RuntimeError(
                f"CRE index request failed ({status}): {body[:200]!r}")
        payload = json.loads(body)
        items = payload.get("data") or []
        if not items:
            break
        for item in items:
            identifier = str(item.get("identifier") or "")
            match = CRE_RE.match(identifier)
            if not match:
                continue
            term, date = int(match.group(1)), match.group(2)
            if term not in terms or date >= cutoff:
                continue
            documents[identifier] = {
                "identifier": identifier, "term": str(term), "date": date}
        offset += 100
        if offset > 5000:
            break
        time.sleep(0.5)
    ordered = [documents[key] for key in sorted(
        documents, key=lambda key: (documents[key]["date"], key))]
    target = out_root / "raw" / "europarl" / "cre_index.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({
        "cutoff_date": cutoff,
        "terms": list(terms),
        "documents": ordered,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return ordered


def _cre_urls(identifier: str) -> Iterable[str]:
    for suffix in ("-REV", "", "-PRV"):
        stem = f"{identifier}{suffix}"
        yield f"{EP_DISTRIBUTION}/{identifier}/{stem}.xml"


def fetch_cre(identifier: str, *,
              delay: float = 0.5) -> Tuple[str, str, bytes]:
    """Fetch the current CRE XML for one sitting; empty bytes = no match."""
    last_error = ""
    for url in _cre_urls(identifier):
        time.sleep(delay)
        status, body = _request(url)
        if status == 200 and body:
            if (b'MEPID="125110"' in body
                    or b"MEPID='125110'" in body):
                return identifier, url, body
            return identifier, url, b""
        last_error = f"{status}:{len(body)}"
    return identifier, f"error:{last_error}", b""


def _chapter_title(chapter: ET.Element) -> str:
    for language in ("EL", "EN"):
        for element in chapter.findall("TL-CHAP"):
            if element.get("VL") != language:
                continue
            title = "".join(element.itertext()).strip()
            if title:
                return title
    for element in chapter.findall("TL-CHAP"):
        title = "".join(element.itertext()).strip()
        if title:
            return title
    return ""


def parse_cre(identifier: str, url: str, body: bytes) -> List[Dict[str, Any]]:
    """Return Androulakis interventions from one CRE XML."""
    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:
        raise ValueError(f"{identifier}: malformed XML: {exc}") from exc
    match = CRE_RE.match(identifier)
    if not match:
        return []
    date = match.group(2)
    doc_hash = hashlib.sha1(identifier.encode("utf-8")).hexdigest()[:8]
    records: List[Dict[str, Any]] = []
    intervention_index = 0
    for chapter in root.findall(".//CHAPTER"):
        title = _chapter_title(chapter)
        title_norm = _normalise(title)
        stance = ("vote_explanation"
                  if any(marker in title_norm for marker in (
                      "εξηγηση ψηφου", "εξηγησεις ψηφου",
                      "αιτιολογηση ψηφου", "αιτιολογησεις ψηφου",
                      "vote explanation", "explanations of vote"))
                  else "speech")
        for intervention in chapter.findall("INTERVENTION"):
            orateur = intervention.find("ORATEUR")
            if orateur is None or str(orateur.get("MEPID") or "") != str(
                    EP_PERSON_ID):
                continue
            intervention_index += 1
            paragraphs = [
                "".join(part.itertext()).strip()
                for part in intervention.findall("PARA")
            ]
            raw_text = "\n\n".join(part for part in paragraphs if part)
            text = clean_speech_text(raw_text)
            if not text:
                continue
            written = bool(WRITTEN_RE.search(raw_text[:200]))
            if written:
                stance = "vote_explanation"
            language = str(orateur.get("LG") or "").upper()
            if language not in ("EL", "EN"):
                language = ("EL" if re.search(r"[Α-Ωα-ω]", text) else "EN")
            record_id = (
                f"epar-{date.replace('-', '')}-{doc_hash}-"
                f"c{intervention_index:03d}")
            records.append({
                "record_id": record_id,
                "agent_id": AGENT_ID,
                "sitting_date": date,
                "debate_title": title or "Plenary debate",
                "original_language": language,
                "speaker_role": "MEP (S&D / PASOK-KINAL)",
                "party": "S&D",
                "speaker_name": "Nikos Androulakis",
                "ep_person_id": EP_PERSON_ID,
                "text": text,
                "stance": stance,
                "delivery": "written" if written else "oral",
                "source": "europarl-cre",
                "source_url": url,
                "document_id": identifier,
                "intervention_index": intervention_index,
            })
    return records


def harvest(args: argparse.Namespace) -> List[Dict[str, Any]]:
    out_root = Path(args.out_root).expanduser().resolve()
    index_path = out_root / "raw" / "europarl" / "cre_index.json"
    if index_path.is_file() and not args.refresh_index:
        index = json.loads(index_path.read_text(encoding="utf-8"))["documents"]
    else:
        index = fetch_cre_index(
            out_root, cutoff=args.cutoff_date, terms=EP_TERMS)
    if args.limit:
        index = index[:args.limit]
    print(f"CRE sittings before {args.cutoff_date}: {len(index)}", flush=True)

    records: List[Dict[str, Any]] = []
    failures: List[str] = []
    fetched = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(
            fetch_cre, item["identifier"], delay=args.request_delay): item
            for item in index}
        for future in as_completed(futures):
            item = futures[future]
            identifier = item["identifier"]
            try:
                _, url, body = future.result()
            except Exception as exc:  # noqa: BLE001 — one sitting is data
                failures.append(f"{identifier}: fetch: {exc}")
                continue
            fetched += 1
            if not body:
                if url.startswith("error"):
                    failures.append(f"{identifier}: {url}")
                continue
            try:
                parsed = parse_cre(identifier, url, body)
            except ValueError as exc:
                failures.append(str(exc))
                continue
            if parsed:
                cache = out_root / "raw" / "europarl" / "cre_xml"
                cache.mkdir(parents=True, exist_ok=True)
                (cache / f"{identifier}.xml").write_bytes(body)
                records.extend(parsed)
                print(f"  {identifier}: {len(parsed)} Androulakis "
                      f"intervention(s)", flush=True)
            if fetched % 25 == 0:
                print(f"  fetched {fetched}/{len(index)}", flush=True)

    records.sort(key=lambda row: (
        row["sitting_date"], row["document_id"], row["intervention_index"]))
    before_dedupe = len(records)
    seen_text: Dict[str, str] = {}
    deduped: List[Dict[str, Any]] = []
    for record in records:
        digest = hashlib.sha1(record["text"].encode("utf-8")).hexdigest()
        if digest in seen_text:
            continue
        seen_text[digest] = record["record_id"]
        deduped.append(record)
    records = deduped
    raw_path = out_root / "raw" / "nikos_androulakis_europarl.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text("".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8")
    summary = {
        "harvested_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cutoff_date": args.cutoff_date,
        "sittings_scanned": len(index),
        "sittings_fetched": fetched,
        "records_before_dedupe": before_dedupe,
        "exact_duplicates_removed": before_dedupe - len(records),
        "records": len(records),
        "first_date": records[0]["sitting_date"] if records else "",
        "last_date": records[-1]["sitting_date"] if records else "",
        "languages": sorted({row["original_language"] for row in records}),
        "stances": sorted({row["stance"] for row in records}),
        "failures": failures,
        "raw_path": str(raw_path),
    }
    (out_root / "raw" / "nikos_androulakis_europarl_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return records


def load_raw(out_root: Path) -> List[Dict[str, Any]]:
    raw_path = out_root / "raw" / "nikos_androulakis_europarl.jsonl"
    if not raw_path.is_file():
        raise SystemExit(f"raw JSONL not found: {raw_path}")
    rows = []
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _payload_rows(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert raw records to the project RAG payload shape (parent chunks)."""
    rows = []
    for record in records:
        rows.append({
            "chunk_id": record["record_id"],
            "agent_id": AGENT_ID,
            "topic": record["debate_title"],
            "stance": record["stance"],
            "text": record["text"],
            "metadata": {
                "sitting_date": record["sitting_date"],
                "session_date": record["sitting_date"],
                "session_id": f"europarl-{record['sitting_date']}",
                "source": record["source"],
                "source_url": record["source_url"],
                "document_id": record["document_id"],
                "debate_title": record["debate_title"],
                "original_language": record["original_language"],
                "speaker_role": record["speaker_role"],
                "speaker_name": record["speaker_name"],
                "speaker_id": f"ep-{EP_PERSON_ID}",
                "party": record["party"],
                "intervention_index": record["intervention_index"],
                "is_presiding": False,
                "chunk_method": "sentence",
                "pipeline_version": "europarl-cre-v1",
                "corpus_schema": "europarl-cre-v1",
            },
        })
    return rows


def _slug_words(text: str) -> int:
    return len(text.split())


def ingest(args: argparse.Namespace, records: Sequence[Dict[str, Any]]) -> None:
    out_root = Path(args.out_root).expanduser().resolve()
    payload_path = out_root / "rag" / "personas" / f"{AGENT_ID}.json"
    payload_path.parent.mkdir(parents=True, exist_ok=True)
    payload_path.write_text(
        json.dumps(_payload_rows(records), ensure_ascii=False) + "\n",
        encoding="utf-8")

    os.environ["TALOS_PROJECT_ROOT"] = str(out_root)
    os.environ.setdefault("TALOS_RAG_EMBEDDING_MODEL", "BAAI/bge-m3")
    os.environ.setdefault("TALOS_RAG_COLLECTION", "persona_memory")
    sys.path.insert(0, str(PROJECT_ROOT))
    import app  # noqa: F401,E402 — binds talos_src and the cutoff .env

    from talos_src.core.rag.chunking import chunk_text, sub_chunk_id
    from talos_src.core.rag.schemas import MemoryChunk
    from talos_src.core.rag.vector_store import (
        agent_store_path, get_store)

    chunks: List[MemoryChunk] = []
    dropped = 0
    for record in records:
        prefix = (
            "[Speaker: Nikos Androulakis | Role: MEP (S&D / PASOK-KINAL) "
            f"| Date: {record['sitting_date']} "
            f"| Debate: {record['debate_title']}]")
        max_words = max(60, 200 - _slug_words(prefix))
        pieces = chunk_text(
            record["text"], target_words=160, overlap_words=30,
            min_words=40, max_words=max_words)
        kept = [piece for piece in pieces if piece.word_count >= 40]
        dropped += len(pieces) - len(kept)
        if not kept:
            continue
        parent_metadata = {
            "sitting_date": record["sitting_date"],
            "session_date": record["sitting_date"],
            "session_id": f"europarl-{record['sitting_date']}",
            "source": record["source"],
            "source_url": record["source_url"],
            "document_id": record["document_id"],
            "debate_title": record["debate_title"],
            "original_language": record["original_language"],
            "speaker_role": record["speaker_role"],
            "speaker_name": record["speaker_name"],
            "speaker_id": f"ep-{EP_PERSON_ID}",
            "party": record["party"],
            "intervention_index": record["intervention_index"],
            "is_presiding": False,
            "chunk_method": "sentence",
            "pipeline_version": "europarl-cre-v1",
            "corpus_schema": "europarl-cre-v1",
        }
        for index, piece in enumerate(kept, start=1):
            indexed_text = f"{prefix} {piece.text}".strip()
            metadata = {
                **parent_metadata,
                "parent_chunk_id": record["record_id"],
                "sub_chunk_index": index,
                "sub_chunk_count": len(kept),
                "word_count": piece.word_count,
                "indexed_word_count": _slug_words(indexed_text),
                "chunk_method": "sentence-window-v1",
                "target_words": 160,
                "overlap_words": 30,
                "context_prefix": prefix,
            }
            chunks.append(MemoryChunk(
                chunk_id=sub_chunk_id(record["record_id"], index),
                agent_id=AGENT_ID,
                topic=record["debate_title"],
                stance=record["stance"],
                text=indexed_text,
                metadata=metadata,
            ))

    print(f"raw records: {len(records)}; sub-chunks: {len(chunks)}; "
          f"below-min dropped: {dropped}", flush=True)
    if args.dry_run:
        return
    if not chunks:
        raise SystemExit("no chunks to ingest")

    store = get_store(agent_store_path(args.user, AGENT_ID))
    count = store.merge_agent(
        AGENT_ID, chunks, batch_size=args.batch_size,
        progress=lambda done, total: print(
            f"  embedded {done}/{total}", flush=True)
        if done == total or done % 64 == 0 else None)
    stored = store.count(agent_id=AGENT_ID)
    print(f"stored {stored} points for {AGENT_ID} (merged {count})",
          flush=True)

    stance_dir = agent_store_path(args.user, AGENT_ID).parent.parent \
        / "rag" / "stances"
    stance_dir.mkdir(parents=True, exist_ok=True)
    stance_path = stance_dir / "europarl-persona-bge-m3.json"
    stance_path.write_text(
        json.dumps([chunk.model_dump() for chunk in chunks],
                   ensure_ascii=False) + "\n",
        encoding="utf-8")
    manifest = {
        "agent_id": AGENT_ID,
        "source": "europarl-cre",
        "cutoff_date": args.cutoff_date,
        "raw_records": len(records),
        "sub_chunks": len(chunks),
        "stored_points": stored,
        "embedding_model": os.environ.get("TALOS_RAG_EMBEDDING_MODEL"),
        "collection": os.environ.get("TALOS_RAG_COLLECTION"),
        "first_date": records[0]["sitting_date"] if records else "",
        "last_date": records[-1]["sitting_date"] if records else "",
        "stances": sorted({chunk.stance for chunk in chunks}),
        "languages": sorted({record["original_language"] for record in records}),
        "stance_archive": str(stance_path),
    }
    (out_root / "raw" / "nikos_androulakis_europarl_ingest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Harvest and ingest Androulakis's pre-cutoff EP record.")
    parser.add_argument(
        "--out-root", default="data/temporal_cutoff_20230509")
    parser.add_argument("--cutoff-date", default=DEFAULT_CUTOFF)
    parser.add_argument("--user", default="Panos")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--request-delay", type=float, default=0.5,
                        help="Seconds to wait before each CRE fetch")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit CRE sittings (network smoke test)")
    parser.add_argument("--refresh-index", action="store_true",
                        help="Refetch the CRE document index instead of "
                             "reusing raw/europarl/cre_index.json")
    parser.add_argument("--harvest-only", action="store_true")
    parser.add_argument("--ingest-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root).expanduser().resolve()
    if args.ingest_only:
        records = load_raw(out_root)
    else:
        records = harvest(args)
    if not args.harvest_only:
        ingest(args, records)


if __name__ == "__main__":
    main()
