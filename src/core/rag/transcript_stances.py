"""Distil a politician's parliamentary speeches into persona memory chunks.

The collector's transcript format is a header line followed by numbered
speech blocks (``[1] ...``). Short blocks are interjections, not positions;
only substantial passages are sent to the distiller. The distiller is any
callable ``(system, user) -> str`` returning a JSON array of
``{"topic", "stance", "text"}`` — in production the configured chat model,
in tests a scripted stub. Every emitted chunk carries the source filename,
sitting date and party so retrieval results stay auditable.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from pydantic import ValidationError

from .schemas import MemoryChunk

_BLOCK_RE = re.compile(r"^\[(\d+)\]\s*", re.MULTILINE)
_SENTENCE_RE = re.compile(r"(?<=[.!;·])\s+")

DISTILL_SYSTEM = """You extract the political positions a speaker states in a \
parliamentary transcript passage. Reply with a JSON array only — no prose and \
no markdown fences. Each item is an object with exactly three string fields:
"topic" (a short English theme, e.g. "Rule of law"),
"stance" (a short label, e.g. "demands", "opposes", "defends"), and
"text" (one self-contained English sentence stating the position, in the \
speaker's voice, grounded only in the passage). Emit at most four items. Do \
not invent numbers, names or events that are not in the passage; if the \
passage contains no clear position, reply with an empty array."""


class StanceExtractionError(ValueError):
    """The transcript or the distiller's reply is not usable."""


@dataclass(frozen=True)
class SpeechBlock:
    index: int
    text: str


def parse_speeches(text: str) -> List[SpeechBlock]:
    """Split a numbered transcript into speech blocks, header discarded."""
    matches = list(_BLOCK_RE.finditer(text))
    blocks: List[SpeechBlock] = []
    for position, match in enumerate(matches):
        end = matches[position + 1].start() if position + 1 < len(matches) \
            else len(text)
        body = text[match.end():end].strip()
        if body:
            blocks.append(SpeechBlock(int(match.group(1)), body))
    if not blocks:
        raise StanceExtractionError(
            "transcript has no numbered speech blocks")
    return blocks


def substantive(blocks: Sequence[SpeechBlock],
                min_chars: int = 300) -> List[SpeechBlock]:
    """Drop interjections: only passages long enough to state a position."""
    return [block for block in blocks if len(block.text) >= min_chars]


def _hard_split(text: str, limit: int) -> List[str]:
    pieces: List[str] = []
    while len(text) > limit:
        cut = text.rfind(" ", 0, limit + 1)
        if cut <= 0:
            cut = limit
        pieces.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        pieces.append(text)
    return pieces


def split_passages(block: SpeechBlock, max_chars: int = 4000) -> List[str]:
    """Group a block's sentences into passages no longer than ``max_chars``."""
    text = re.sub(r"\s+", " ", block.text).strip()
    if not text:
        return []
    sentences = [sentence.strip() for sentence in _SENTENCE_RE.split(text)
                 if sentence.strip()]
    passages: List[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                passages.append(current)
                current = ""
            passages.extend(_hard_split(sentence, max_chars))
            continue
        candidate = f"{current} {sentence}".strip()
        if len(candidate) > max_chars:
            passages.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        passages.append(current)
    return passages


def _extract_json(raw: str) -> List[Dict[str, object]]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise StanceExtractionError(
            "distiller did not return a JSON array")
    try:
        payload = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise StanceExtractionError(
            f"distiller returned invalid JSON: {exc}") from exc
    if not isinstance(payload, list):
        raise StanceExtractionError("distiller reply is not a JSON array")
    return payload


def _item_to_chunk(item: object, *, chunk_id: str, agent_id: str,
                   metadata: Dict[str, str]) -> MemoryChunk:
    if not isinstance(item, dict):
        raise StanceExtractionError(
            f"distilled item for {chunk_id} is not an object")
    for field in ("topic", "stance", "text"):
        if not isinstance(item.get(field), str) or not item[field].strip():
            raise StanceExtractionError(
                f"distilled item for {chunk_id} is missing '{field}'")
    try:
        return MemoryChunk(
            chunk_id=chunk_id, agent_id=agent_id,
            topic=item["topic"], stance=item["stance"], text=item["text"],
            metadata=dict(metadata))
    except ValidationError as exc:
        raise StanceExtractionError(
            f"distilled item for {chunk_id} is invalid: {exc}") from exc


def distill_passages(
        passages: Sequence[str], *, agent_id: str,
        complete: Callable[[str, str], str], source: str,
        sitting_date: str = "", political_party: str = "",
        chunk_prefix: str = "chunk", max_items: int = 4,
) -> List[MemoryChunk]:
    """Turn passages into chunks, one distiller call per passage."""
    metadata = {key: value for key, value in {
        "source": source, "sitting_date": sitting_date,
        "political_party": political_party}.items() if value}
    chunks: List[MemoryChunk] = []
    for passage_index, passage in enumerate(passages, start=1):
        raw = complete(DISTILL_SYSTEM, f"PASSAGE:\n{passage}")
        items = _extract_json(raw)
        seen: set[str] = set()
        item_index = 0
        for item in items[:max_items]:
            text = (item.get("text") if isinstance(item, dict) else None)
            if not isinstance(text, str):
                raise StanceExtractionError(
                    f"distilled item for passage {passage_index} "
                    "is missing 'text'")
            normalized = " ".join(text.split()).lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            item_index += 1
            chunk_id = f"{chunk_prefix}-{passage_index:02d}-{item_index:02d}"
            chunks.append(_item_to_chunk(
                item, chunk_id=chunk_id, agent_id=agent_id,
                metadata=metadata))
    return chunks


def extract_stances(
        path: Path | str, *, agent_id: str,
        complete: Callable[[str, str], str], chunk_prefix: str = "chunk",
        min_chars: int = 300, max_passage_chars: int = 4000,
        sitting_date: str = "", political_party: str = "",
) -> List[MemoryChunk]:
    """Read a numbered transcript file and distil its positions."""
    file_path = Path(path)
    if not file_path.is_file():
        raise StanceExtractionError(f"transcript not found: {file_path}")
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise StanceExtractionError(
            f"could not read {file_path}: {exc}") from exc

    blocks = substantive(parse_speeches(text), min_chars=min_chars)
    if not blocks:
        raise StanceExtractionError(
            f"{file_path} has no substantive speech blocks")
    passages = [passage for block in blocks
                for passage in split_passages(block, max_passage_chars)]
    return distill_passages(
        passages, agent_id=agent_id, complete=complete,
        source=file_path.name, sitting_date=sitting_date,
        political_party=political_party, chunk_prefix=chunk_prefix)
