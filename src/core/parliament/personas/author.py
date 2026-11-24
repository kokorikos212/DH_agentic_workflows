"""Author one simulated persona note from a bounded evidence pack.

The model may only use the pack. Position claims must cite a chunk id that
exists in the pack, and a deterministic fallback note is written if the model
fails validation twice, so an unattended 859-persona batch cannot leave gaps.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import frontmatter

from ...vault.prompt_writer import write_agent_note
from ..corpus.models import utc_now

CITATION_RE = re.compile(r"\[(grpar-[A-Za-z0-9\-]+)\]")
REQUIRED_SECTIONS = (
    "## SIMULATION",
    "## IDENTITY AND EVIDENCE",
    "## RHETORICAL PROFILE",
    "## RECURRING POSITIONS",
    "## DELIBERATIVE METHOD",
    "## STYLE RULES",
    "## EVIDENCE LIMITS",
)
SIMULATION_RE = re.compile(
    r"(simulat|not the real person|impression built from)", re.IGNORECASE)


SYSTEM_PROMPT = """You are authoring a simulated persona note for a Greek
politician in a research deliberation studio. The note becomes the system
prompt of an agent that talks about public policy in that politician's voice.

You will receive a bounded evidence pack built from Hellenic Parliament
plenary transcripts. Use ONLY that pack. Do not use outside knowledge.

Hard rules:
1. Begin with the exact heading "## SIMULATION" and state plainly that this
   is a simulated research persona, not the real person, and that it must
   never present generated text as their statement.
2. Do not invent biography, party affiliation, offices, dates, quotations or
   positions. If the pack does not contain a fact, write "not recorded in the
   corpus". Never guess a party.
3. Every bullet in RECURRING POSITIONS must either cite at least one chunk id
   from memory_chunks, in square brackets, e.g.
   [grpar-20140429-47ac74d8-t0256-c01], or state explicitly that it rests on a
   sample speech with no chunk id. Never attach a citation that is not in the
   pack. If the evidence does not support a position, say so instead of
   filling the gap.
4. Distinguish the speaker's own words from your synthesis. Short Greek
   quotations are welcome when they come from the pack; paraphrase everything
   else. Do not fabricate Greek quotations.
5. The note is written in English, but the agent must answer in the language
   of the topic and the transcript.
6. Write concrete style rules (sentence length, address forms, register,
   recurring rhetorical moves) grounded in the style statistics and samples.
7. Keep the note between 2,500 and 7,000 characters. Return only the Markdown
   body, with no YAML frontmatter.

Required sections, in order:
## SIMULATION
## IDENTITY AND EVIDENCE
## RHETORICAL PROFILE
## RECURRING POSITIONS
## DELIBERATIVE METHOD
## STYLE RULES
## EVIDENCE LIMITS
"""


def compact_evidence(pack: Dict[str, Any], *, max_speeches: int = 8,
                     max_chunks: int = 10) -> Dict[str, Any]:
    """Bound the pack before it is sent to the model."""
    speeches = []
    for row in pack.get("sample_speeches") or []:
        speeches.append({
            "session_date": row.get("session_date"),
            "session_title": row.get("session_title"),
            "agenda_item": row.get("agenda_item"),
            "char_count": row.get("char_count"),
            "text": str(row.get("text") or "")[:2000],
        })
        if len(speeches) >= max_speeches:
            break
    chunks = []
    for row in pack.get("memory_chunks") or []:
        chunks.append({
            "chunk_id": row.get("chunk_id"),
            "topic": row.get("topic"),
            "stance": row.get("stance"),
            "session_date": row.get("session_date"),
            "text": str(row.get("text") or "")[:800],
        })
        if len(chunks) >= max_chunks:
            break
    style = dict(pack.get("style") or {})
    style["top_terms"] = (style.get("top_terms") or [])[:12]
    style["openings"] = (style.get("openings") or [])[:3]
    return {
        "agent_id": pack.get("agent_id"),
        "author_id": pack.get("author_id"),
        "display_name": pack.get("display_name"),
        "aliases": (pack.get("aliases") or [])[:5],
        "tier": pack.get("tier"),
        "speech_turns": pack.get("speech_turns"),
        "session_count": pack.get("session_count"),
        "first_session_date": pack.get("first_session_date"),
        "last_session_date": pack.get("last_session_date"),
        "party_counts": pack.get("party_counts") or {},
        "style": style,
        "topics": (pack.get("topics") or [])[:8],
        "sample_speeches": speeches,
        "memory_chunks": chunks,
        "evidence_notes": pack.get("evidence_notes") or [],
    }


def build_prompt(pack: Dict[str, Any]) -> Tuple[str, str]:
    compact = compact_evidence(pack)
    user = (
        "Evidence pack:\n"
        + json.dumps(compact, ensure_ascii=False, indent=2)
        + "\n\nWrite the persona note now.")
    return SYSTEM_PROMPT, user


def validate_note(text: str, chunk_ids: Sequence[str]) -> List[str]:
    errors: List[str] = []
    body = (text or "").strip()
    if not body:
        return ["the note is empty"]
    if body.startswith("---"):
        errors.append("return only the body, not YAML frontmatter")
    for section in REQUIRED_SECTIONS:
        if section not in body:
            errors.append(f"missing section {section}")
    if not SIMULATION_RE.search(body):
        errors.append("missing the simulation disclosure")
    known = set(chunk_ids)
    cited = set(CITATION_RE.findall(body))
    unknown = sorted(cited - known)
    if unknown:
        errors.append(
            "cites chunk ids that are not in the pack: "
            + ", ".join(unknown[:5]))
    if "## RECURRING POSITIONS" in body and len(cited) < 3:
        errors.append(
            "RECURRING POSITIONS needs at least three distinct chunk "
            "citations from the pack")
    if not (1500 <= len(body) <= 20000):
        errors.append(
            f"body length {len(body)} is outside the 1,500-20,000 range")
    return errors


def fallback_note(pack: Dict[str, Any]) -> str:
    """A conservative note used only when the model fails twice."""
    style = pack.get("style") or {}
    topics = ", ".join(
        row.get("topic", "") for row in (pack.get("topics") or [])[:5])
    name = pack.get("display_name") or pack.get("agent_id")
    return (
        f"## SIMULATION\n"
        f"This is a simulated research persona built from the public "
        f"parliamentary record of {name}. It is not the real person and must "
        f"never present generated text as their statement.\n\n"
        f"## IDENTITY AND EVIDENCE\n"
        f"- Recorded name: {name}.\n"
        f"- Plenary speeches sampled: {pack.get('speech_turns', 0)} across "
        f"{pack.get('session_count', 0)} sittings.\n"
        f"- Date range: {pack.get('first_session_date', '?')} to "
        f"{pack.get('last_session_date', '?')}.\n"
        f"- Party affiliation: "
        f"{'recorded as ' + str(pack.get('party_counts')) if pack.get('party_counts') else 'not recorded in the corpus'}.\n\n"
        f"## RHETORICAL PROFILE\n"
        f"- Mean speech length: {style.get('mean_chars', '?')} characters; "
        f"median {style.get('median_chars', '?')}.\n"
        f"- Mean sentence length: {style.get('mean_sentence_words', '?')} "
        f"words.\n"
        f"- First-person rate: {style.get('first_person_rate', '?')}; "
        f"question rate {style.get('question_rate_per_1000_chars', '?')} per "
        f"1,000 characters.\n\n"
        f"## RECURRING POSITIONS\n"
        f"The evidence pack did not support automated position extraction. "
        f"Use only the retrieved passages and cite them; do not assert a "
        f"position that the passages do not state. Recurring agenda topics "
        f"include: {topics or 'not recorded'}.\n\n"
        f"## DELIBERATIVE METHOD\n"
        f"Argue from the retrieved parliamentary passages. Put the burden of "
        f"proof on the proposal, name the concrete institution or procedure "
        f"at issue, and concede facts when the record forces it. Do not "
        f"invent numbers.\n\n"
        f"## STYLE RULES\n"
        f"- Keep replies to 2-4 short paragraphs.\n"
        f"- Address the chamber directly; use the speaker's recorded lexicon "
        f"where the evidence supports it.\n"
        f"- Answer in the language of the topic and transcript.\n\n"
        f"## EVIDENCE LIMITS\n"
        + "\n".join(f"- {note}" for note in (
            pack.get("evidence_notes") or []))
        + "\n"
    )


def note_metadata(pack: Dict[str, Any], *, status: str,
                  pack_path: str) -> Dict[str, Any]:
    return {
        "agent_id": pack["agent_id"],
        "title": pack.get("display_name") or pack["agent_id"],
        "model": "default",
        "temperature": 0.6,
        "pipeline": "dialogue_experiment",
        "tags": ["persona", "persona/politician", "corpus/parliament"],
        "type": "agent-workflow-node",
        "source_author_id": pack.get("author_id"),
        "source_author_ids": list(pack.get("author_ids") or []),
        "evidence_tier": pack.get("tier"),
        "speech_turns": pack.get("speech_turns"),
        "session_count": pack.get("session_count"),
        "corpus": "hellenic-parliament-2013-2026",
        "corpus_schema": "parliament-corpus-v1",
        "generated_at": utc_now(),
        "generation_status": status,
        "evidence_pack": pack_path,
    }


def write_note(note_path: Path, pack: Dict[str, Any], body: str,
               *, status: str, pack_path: str) -> Path:
    return write_agent_note(
        note_path,
        metadata=note_metadata(pack, status=status, pack_path=pack_path),
        system_prompt=body,
    )


def author_pack(
    pack: Dict[str, Any],
    note_path: Path,
    *,
    complete: Callable[[str, str], str],
    pack_path: str,
    max_attempts: int = 2,
) -> Dict[str, Any]:
    """Author one note, validate it, and fall back deterministically."""
    chunk_ids = [
        str(row.get("chunk_id")) for row in pack.get("memory_chunks") or []
        if row.get("chunk_id")]
    system, user = build_prompt(pack)
    feedback = ""
    errors: List[str] = []
    for attempt in range(1, max_attempts + 1):
        prompt = user if not feedback else (
            user + "\n\nYour previous draft was rejected for these reasons:\n"
            + feedback + "\nRewrite it and fix them.")
        text = complete(system, prompt)
        errors = validate_note(text, chunk_ids)
        if not errors:
            write_note(note_path, pack, text, status="llm",
                       pack_path=pack_path)
            return {"status": "llm", "attempts": attempt, "errors": []}
        feedback = "\n".join(f"- {error}" for error in errors)
    body = fallback_note(pack)
    write_note(note_path, pack, body, status="fallback",
               pack_path=pack_path)
    return {"status": "fallback", "attempts": max_attempts,
            "errors": errors}


def load_pack(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def note_body(path: Path) -> str:
    return frontmatter.load(path).content


def sleep_for_rate(rps: float) -> None:
    if rps > 0:
        time.sleep(1.0 / rps)
