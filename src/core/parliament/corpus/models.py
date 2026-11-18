"""Shared dataclasses, schema versions and date helpers for the corpus."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional

SCHEMA_VERSION = "parliament-corpus-v1"
PIPELINE_VERSION = "corpus-v1"

_GREEK_DATE_RE = re.compile(
    r"^(?P<day>\d{2})/(?P<month>\d{2})/(?P<year>\d{4})"
    r"(?:\s*\((?P<variant>[^)]*)\))?$")
_ISO_DATE_RE = re.compile(r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})$")


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp with a trailing ``Z``."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def split_date_label(value: str) -> tuple[str, str]:
    """Return ``(ISO date, variant)`` from ``DD/MM/YYYY (πρωί)`` or ISO input.

    The archive labels same-day morning/afternoon sittings with a
    parenthetical variant. The variant is kept for provenance and uniqueness,
    while the ISO date is what catalogues and splits sort on.
    """
    text = (value or "").strip()
    iso_match = _ISO_DATE_RE.match(text)
    if iso_match:
        parts = {key: int(iso_match.group(key))
                 for key in ("year", "month", "day")}
        date(**parts)
        return text, ""
    match = _GREEK_DATE_RE.match(text)
    if not match:
        raise ValueError(f"not a session date: {value!r}")
    parts = {key: int(match.group(key))
             for key in ("year", "month", "day")}
    parsed = date(**parts)
    return parsed.isoformat(), (match.group("variant") or "").strip()


def normalize_session_date(value: str) -> str:
    """Normalize a session date to ``YYYY-MM-DD``."""
    return split_date_label(value)[0]


@dataclass(frozen=True)
class TranscriptCandidate:
    """One transcript URL discovered on a row or detail page."""

    format: str
    url: str
    label: str = ""
    source: str = "row"

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "TranscriptCandidate":
        return cls(
            format=str(payload.get("format") or "").strip().lower(),
            url=str(payload.get("url") or "").strip(),
            label=str(payload.get("label") or ""),
            source=str(payload.get("source") or "row"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": self.format,
            "url": self.url,
            "label": self.label,
            "source": self.source,
        }


@dataclass
class SessionRef:
    """A catalogued plenary sitting, independent of download state."""

    session_id: str
    session_date: str
    session_date_label: str
    session_variant: str
    session_title: str
    session_details_url: str = ""
    period: str = ""
    series: str = ""
    session_number: str = ""
    description: str = ""
    broadcast_video_url: str = ""
    candidates: List[TranscriptCandidate] = field(default_factory=list)
    first_seen_at: str = ""
    last_seen_at: str = ""
    status: str = "discovered"

    @classmethod
    def from_record(cls, record: Any) -> "SessionRef":
        """Build a ref from ``ParliamentSessionRecord`` or a catalog dict."""
        if isinstance(record, dict):
            candidates = [
                TranscriptCandidate.from_dict(item)
                for item in record.get("candidates") or []
                if isinstance(item, dict) and item.get("url")
            ]
            return cls(
                session_id=str(record.get("session_id") or ""),
                session_date=str(record.get("session_date") or ""),
                session_date_label=str(
                    record.get("session_date_label")
                    or record.get("session_date") or ""),
                session_variant=str(record.get("session_variant") or ""),
                session_title=str(record.get("session_title") or ""),
                session_details_url=str(
                    record.get("session_details_url") or ""),
                period=str(record.get("period") or ""),
                series=str(record.get("series") or ""),
                session_number=str(record.get("session_number") or ""),
                description=str(record.get("description") or ""),
                broadcast_video_url=str(
                    record.get("broadcast_video_url") or ""),
                candidates=candidates,
                first_seen_at=str(record.get("first_seen_at") or ""),
                last_seen_at=str(record.get("last_seen_at") or ""),
                status=str(record.get("status") or "discovered"),
            )

        metadata = dict(getattr(record, "metadata", {}) or {})
        candidates: List[TranscriptCandidate] = []
        for item in metadata.get("transcript_candidates") or []:
            if isinstance(item, dict) and item.get("url"):
                candidates.append(TranscriptCandidate.from_dict(item))
        # Older records (or hand-built ones) may only carry the typed fields.
        typed = (
            ("pdf", getattr(record, "pdf_transcript_url", None)),
            ("docx", getattr(record, "docx_transcript_url", None)),
            ("doc", getattr(record, "doc_transcript_url", None)),
            ("txt", getattr(record, "txt_transcript_url", None)),
        )
        known = {(item.format, item.url) for item in candidates}
        for fmt, url in typed:
            if url and (fmt, url) not in known:
                candidates.append(TranscriptCandidate(fmt, url))
                known.add((fmt, url))
        raw_date = str(getattr(record, "session_date", "") or "")
        try:
            iso_date, variant = split_date_label(raw_date)
        except ValueError:
            iso_date, variant = raw_date, ""
        return cls(
            session_id=str(getattr(record, "session_id", "") or ""),
            session_date=iso_date,
            session_date_label=raw_date,
            session_variant=variant,
            session_title=str(getattr(record, "session_title", "") or ""),
            session_details_url=str(
                getattr(record, "session_details_url", "") or ""),
            period=str(metadata.get("period") or ""),
            series=str(metadata.get("series") or ""),
            session_number=str(metadata.get("session_number") or ""),
            description=str(metadata.get("description") or ""),
            broadcast_video_url=str(
                getattr(record, "broadcast_video_url", "") or ""),
            candidates=candidates,
            status="discovered",
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "session_date": self.session_date,
            "session_date_label": self.session_date_label,
            "session_variant": self.session_variant,
            "session_title": self.session_title,
            "session_details_url": self.session_details_url,
            "period": self.period,
            "series": self.series,
            "session_number": self.session_number,
            "description": self.description,
            "broadcast_video_url": self.broadcast_video_url,
            "candidates": [item.to_dict() for item in self.candidates],
            "first_seen_at": self.first_seen_at,
            "last_seen_at": self.last_seen_at,
            "status": self.status,
        }


@dataclass
class Turn:
    """One speaker-attributed segment of a cleaned sitting."""

    turn_index: int
    segment_type: str
    speaker_name: str
    speaker_name_raw: str
    speaker_key: str
    author_id: str
    speaker_role: str = ""
    speaker_alias: str = ""
    speaker_party: str = ""
    speaker_type: str = "person"
    is_presiding: bool = False
    text: str = ""
    annotations: List[str] = field(default_factory=list)
    quality_flags: List[str] = field(default_factory=list)
    agenda_item: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "segment_type": self.segment_type,
            "speaker_name": self.speaker_name,
            "speaker_name_raw": self.speaker_name_raw,
            "speaker_key": self.speaker_key,
            "author_id": self.author_id,
            "speaker_role": self.speaker_role,
            "speaker_alias": self.speaker_alias,
            "speaker_party": self.speaker_party,
            "speaker_type": self.speaker_type,
            "is_presiding": self.is_presiding,
            "text": self.text,
            "annotations": list(self.annotations),
            "quality_flags": list(self.quality_flags),
            "agenda_item": self.agenda_item,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "Turn":
        return cls(
            turn_index=int(payload.get("turn_index", 0)),
            segment_type=str(payload.get("segment_type") or "speech"),
            speaker_name=str(payload.get("speaker_name") or ""),
            speaker_name_raw=str(payload.get("speaker_name_raw") or ""),
            speaker_key=str(payload.get("speaker_key") or ""),
            author_id=str(payload.get("author_id") or ""),
            speaker_role=str(payload.get("speaker_role") or ""),
            speaker_alias=str(payload.get("speaker_alias") or ""),
            speaker_party=str(payload.get("speaker_party") or ""),
            speaker_type=str(payload.get("speaker_type") or "person"),
            is_presiding=bool(payload.get("is_presiding", False)),
            text=str(payload.get("text") or ""),
            annotations=list(payload.get("annotations") or []),
            quality_flags=list(payload.get("quality_flags") or []),
            agenda_item=str(payload.get("agenda_item") or ""),
        )


@dataclass
class CleanedSession:
    """The cleaned output for one sitting."""

    session_id: str
    session_date: str
    session_date_label: str = ""
    period: str = ""
    series: str = ""
    session_number: str = ""
    session_title: str = ""
    source_url: str = ""
    source_path: str = ""
    source_format: str = ""
    source_sha256: str = ""
    agenda: List[str] = field(default_factory=list)
    preamble: str = ""
    turns: List[Turn] = field(default_factory=list)
    quality: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    pipeline_version: str = PIPELINE_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "session_date": self.session_date,
            "session_date_label": self.session_date_label,
            "period": self.period,
            "series": self.series,
            "session_number": self.session_number,
            "session_title": self.session_title,
            "source_url": self.source_url,
            "source_path": self.source_path,
            "source_format": self.source_format,
            "source_sha256": self.source_sha256,
            "agenda": list(self.agenda),
            "preamble": self.preamble,
            "turns": [turn.to_dict() for turn in self.turns],
            "quality": dict(self.quality),
            "warnings": list(self.warnings),
            "pipeline_version": self.pipeline_version,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "CleanedSession":
        return cls(
            session_id=str(payload.get("session_id") or ""),
            session_date=str(payload.get("session_date") or ""),
            session_date_label=str(payload.get("session_date_label") or ""),
            period=str(payload.get("period") or ""),
            series=str(payload.get("series") or ""),
            session_number=str(payload.get("session_number") or ""),
            session_title=str(payload.get("session_title") or ""),
            source_url=str(payload.get("source_url") or ""),
            source_path=str(payload.get("source_path") or ""),
            source_format=str(payload.get("source_format") or ""),
            source_sha256=str(payload.get("source_sha256") or ""),
            agenda=list(payload.get("agenda") or []),
            preamble=str(payload.get("preamble") or ""),
            turns=[Turn.from_dict(item)
                   for item in payload.get("turns") or []
                   if isinstance(item, dict)],
            quality=dict(payload.get("quality") or {}),
            warnings=list(payload.get("warnings") or []),
            pipeline_version=str(
                payload.get("pipeline_version") or PIPELINE_VERSION),
        )


def coerce_optional(value: Optional[Any]) -> str:
    """Return ``""`` for ``None`` and ``str(value)`` otherwise."""
    return "" if value is None else str(value)
