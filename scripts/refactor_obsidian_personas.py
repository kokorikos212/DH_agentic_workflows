#!/usr/bin/env python3
"""Compile verbose persona dossiers into lean English deliberation prompts.

The persona library was authored for single-turn parliamentary questions: each
``agent.md`` holds a third-person English research dossier (``IDENTITY AND
EVIDENCE``, ``RHETORICAL PROFILE``, ``RECURRING POSITIONS``, ``DELIBERATIVE
METHOD``, ``STYLE RULES``, ``EVIDENCE LIMITS``).  In a peer-to-peer network
every agent also reads the neighbouring statement, so the identical dossier
template made different MPs converge on the same syntax.

This compiler turns each dossier into a lean, first-person **English**
deliberation prompt and moves the original dossier into a collapsible
``<details>`` appendix.  English-native prompts remove the cross-lingual
token bleed that appeared when the runtime bridged Greek prose with English
RAG and system scaffolding.

The transformation is deterministic and idempotent: re-running a file reads
the archived dossier from its ``<details>`` block, so prompt tweaks can be
applied without losing evidence.  A timestamped copy of the whole vault is
written beside it unless ``--no-backup`` is given.
"""

from __future__ import annotations

import argparse
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

HEADERS = (
    "IDENTITY AND EVIDENCE",
    "RHETORICAL PROFILE",
    "RECURRING POSITIONS",
    "DELIBERATIVE METHOD",
    "STYLE RULES",
    "EVIDENCE LIMITS",
)

ARCHIVE_SUMMARY = "Empirical Dossier (Archived)"
_ARCHIVE_RE = re.compile(
    r"<details>\s*<summary>\s*" + re.escape(ARCHIVE_SUMMARY) + r"\s*</summary>"
    r"\s*(.*?)\s*</details>",
    flags=re.DOTALL,
)
_HEADING_PREFIX = re.compile(r"^#{1,6}\s*")
_CHUNK_CITATION = re.compile(r"\s*\[grpar-[^\]]+\]")
#: Greek and Coptic + Greek Extended.  A standalone tonos (U+0384) has no
#: letter to anchor a token match, so the sweep must cover every codepoint.
_GREEK_CLASS = "Ͱ-Ͽἀ-῿"
_GREEK = re.compile(f"[{_GREEK_CLASS}]")
_GREEK_TOKEN = re.compile(f"[{_GREEK_CLASS}][{_GREEK_CLASS}'’\\-]*")

#: Institutional and place names that recur in positions.  Translating them
#: before the Greek-script sweep keeps a sentence grammatical instead of
#: leaving a hole ("the OPEKEPE subsidies scandal", not "the subsidies scandal
#: of").  Longer keys must be applied first; the table is ordered below.
GREEK_GLOSSARY = {
    "πράξεις νομοθετικού περιεχομένου": "legislative acts",
    "αστερίσκους": "asterisks",
    "αστερίσκο": "asterisk",
    "ενίσχυση": "support",
    "γόρδιοι δεσμοί": "Gordian knots",
    "σημεία τομής": "points of intersection",
    "φιλοδώρημα": "tip",
    "δωράκι": "small gift",
    "αισχροκέρδεια": "profiteering",
    "υπερκέρδη": "windfall profits",
    "φοροδιαφυγή": "tax evasion",
    "ακρίβεια": "cost of living",
    "νομοσχέδιο": "bill",
    "κυβέρνηση": "government",
    "δημοκρατία": "democracy",
    "δικαιοσύνη": "justice",
    "υγεία": "health",
    "παιδεία": "education",
    "εργασία": "labour",
    "οικονομία": "economy",
    "ανάπτυξη": "growth",
    "κοινωνία": "society",
    "πολιτεία": "state",
    "βουλή": "Parliament",
    "Δήμος Αρριανών": "the Municipality of Arriana",
    "Ροδόπη": "Rodopi",
    "Θεσσαλονίκη": "Thessaloniki",
    "Θεσσαλονίκης": "Thessaloniki",
    "Ελλάδα": "Greece",
    "Κρήτη": "Crete",
    "πανελλήνιες": "the national university entrance exams",
    "άρθρο": "Article",
    "άρθρου": "Article",
    "αργία": "suspension",
    "ΟΠΕΚΕΠΕ": "OPEKEPE",
    "ΕΣΥ": "the National Health System (ESY)",
    "ΔΕΗ": "the Public Power Corporation (DEI)",
    "ΔΕΠΑ": "the Public Gas Corporation (DEPA)",
    "ΔΕΣΦΑ": "the gas transmission operator (DESFA)",
    "ΕΡΤ": "the public broadcaster (ERT)",
    "ΑΣΕΠ": "the civil-service recruitment authority (ASEP)",
    "ΕΦΚΑ": "the unified social-security fund (EFKA)",
    "ΟΑΣΘ": "the Thessaloniki transport operator (OASTH)",
    "ΚΕΣΥ": "the health council (KESY)",
    "ΚΕΠΑ": "the disability certification centres (KEPA)",
    "ΗΡΑΚΛΗΣ": "the Heracles debt-settlement scheme",
    "ΠΑΣΟΚ": "PASOK",
    "ΣΥΡΙΖΑ": "SYRIZA",
    "ΝΔ": "New Democracy",
    "Ποτάμι": "Potami",
    "ΚΚΕ": "the Communist Party",
}

_GLOSSARY_ORDER = sorted(GREEK_GLOSSARY, key=len, reverse=True)


# ---------------------------------------------------------------------------
# 1. Markdown & section parsing
# ---------------------------------------------------------------------------

def parse_frontmatter_and_body(raw_text: str) -> Tuple[str, str]:
    """Split YAML frontmatter (including its delimiters) from the body."""
    match = re.match(r"^(---\s*\n.*?\n---\s*\n)(.*)$", raw_text,
                     flags=re.DOTALL)
    if match:
        return match.group(1), match.group(2)
    return "", raw_text


def _heading(line: str) -> str:
    """Normalise ``## IDENTITY AND EVIDENCE`` to its uppercase marker."""
    return _HEADING_PREFIX.sub("", line.strip()).strip().rstrip(":").strip()


def extract_sections(body: str) -> Dict[str, List[str]]:
    """Collect bullet lines under each known dossier heading.

    Bullets lose their inline corpus citations: those chunk ids are audit
    metadata, already preserved in the archived dossier, and reading them
    aloud inside the prompt is what made agents recite old bills.
    """
    sections: Dict[str, List[str]] = {marker: [] for marker in HEADERS}
    current: str | None = None
    for line in body.splitlines():
        if line.lstrip().startswith("#"):
            heading = _heading(line)
            current = heading if heading in sections else None
            continue
        stripped = line.strip()
        if current and stripped.startswith("- "):
            bullet = _CHUNK_CITATION.sub("", stripped[2:]).strip()
            if bullet:
                sections[current].append(bullet)
    return sections


def strip_audit_caveats(text: str) -> str:
    """Remove corpus-limitation parentheticals so the agent speaks naturally."""
    text = re.sub(
        r"\s*\([^)]*(?:chunk id|sample speech|not in the corpus|"
        r"recorded in the corpus)[^)]*\)",
        "", text, flags=re.IGNORECASE)
    text = re.split(r";\s*(?:treat this as|the pack|so treat|no chunk)",
                    text, maxsplit=1)[0]
    return text.strip().rstrip(".")


def strip_greek_paren_quotes(text: str) -> str:
    """Remove inline Greek parenthetical glosses and quoted Greek phrases.

    A pure English prompt must not prime the multilingual BPE vocabulary with
    Greek tokens; the archived dossier keeps the originals for audit.  Greek
    transcripts use ``«...»`` as well as ASCII double quotes, so both are
    handled here.
    """
    cleaned = re.sub(
        rf'\s*\("[^"]*[{_GREEK_CLASS}][^"]*"(?:,\s*"[^"]*")*\)', "", text)
    cleaned = re.sub(
        rf'\s*"[^"]*[{_GREEK_CLASS}][^"]*"', "", cleaned)
    cleaned = re.sub(r"\s*«[^»]*»", "", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def apply_glossary(text: str) -> str:
    """Translate the recurring institutional names into English first."""
    for greek in _GLOSSARY_ORDER:
        text = text.replace(greek, GREEK_GLOSSARY[greek])
    return text


def strip_greek_script(text: str) -> str:
    """Remove any remaining Greek-script token and tidy leftover punctuation."""
    text = _GREEK_TOKEN.sub(" ", text)
    # Standalone tonos and Greek punctuation have no letter to anchor a token.
    text = _GREEK.sub(" ", text)
    text = re.sub(r"«\s*»", "", text)
    text = text.replace("«", "").replace("»", "")
    text = re.sub(r"\.{3,}", "…", text)
    text = re.sub(r"\(\s*[,;:]?\s*\)", "", text)
    text = re.sub(r'"\s*"', "", text)
    text = re.sub(
        r"\b(?:in|of|from|to|at|near|around|and|or|but|the)\s*([,.;:])",
        r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([(])\s+", r"\1", text)
    text = re.sub(r"\s+([)])", r"\1", text)
    text = re.sub(r",\s*,", ",", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip(" ,;:.")


def _english(text: str) -> str:
    """Dossier prose -> English-only prose.

    Glossary first: a quoted Greek word that has an English gloss becomes a
    readable English phrase instead of a hole in the sentence.  Remaining
    Greek quotes and bare Greek tokens are then removed.
    """
    cleaned = apply_glossary(strip_audit_caveats(text))
    cleaned = strip_greek_paren_quotes(cleaned)
    return strip_greek_script(cleaned)


def _clip(text: str, limit: int) -> str:
    """Keep one compact clause; long dossier bullets would double the prompt."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,.;:")
    return cut + "…"


# ---------------------------------------------------------------------------
# 2. Empirical feature extraction
# ---------------------------------------------------------------------------

def _fallback_name(md_file: Path) -> str:
    """An English display name derived from the library directory or stem.

    Library notes are ``agents/<agent_id>/agent.md``; their frontmatter title
    is usually Greek, so the transliterated directory name is the safest
    English fallback.
    """
    stem = md_file.parent.name if md_file.name == "agent.md" else md_file.stem
    stem = re.sub(r"^\d+[_\-\s]+", "", stem)
    stem = re.sub(r"[_\-\s]+agent$", "", stem, flags=re.IGNORECASE)
    return stem.replace("_", " ").replace("-", " ").title()


def _display_name(bullets: List[str], fallback: str) -> str:
    """Prefer a Latin-script pack name; otherwise use the English fallback."""
    for bullet in bullets:
        for pattern in (r"Display name in the pack:\s*([^;.\n]+)",
                        r"Recorded name:\s*([^;.\n]+)"):
            match = re.search(pattern, bullet)
            if match:
                name = match.group(1).strip()
                if name and not _GREEK.search(name):
                    return name
    clean_fallback = strip_greek_script(fallback).strip()
    return clean_fallback or "The Speaker"


def extract_persona_profile(sections: Dict[str, List[str]],
                            fallback_name: str) -> Dict[str, Any]:
    """Extract English traits and substantive positions from dossier bullets."""
    identity = sections.get("IDENTITY AND EVIDENCE", [])
    rhetoric = sections.get("RHETORICAL PROFILE", [])
    positions = sections.get("RECURRING POSITIONS", [])
    method = sections.get("DELIBERATIVE METHOD", [])
    style = sections.get("STYLE RULES", [])

    display_name = _display_name(identity, fallback_name)

    identity_notes: List[str] = []
    for bullet in identity:
        low = bullet.lower()
        if not any(marker in low for marker in (
                "self-description", "describes himself", "describes herself")):
            continue
        cleaned = _english(bullet)
        cleaned = re.sub(
            r"^Self-description present in the samples:\s*", "", cleaned,
            flags=re.IGNORECASE)
        cleaned = _clip(cleaned, 140)
        low_clean = cleaned.lower()
        if (len(cleaned) >= 40
                and "not recorded" not in low_clean
                and "not in the corpus" not in low_clean
                and not re.search(r"\b(?:as|in|to|of)\s*[.,;]", cleaned)):
            identity_notes.append(
                _sentence(cleaned[0].upper() + cleaned[1:]))

    register_notes: List[str] = []
    for bullet in rhetoric + style:
        low = bullet.lower()
        # Both "Sentence length is moderate: mean 16.19 words" and
        # "Sentences are long: mean 19.97 words, ... sentences per speech"
        # describe the period; "Long-form speaker: mean 834.5 words" is
        # speech length and must not masquerade as one.
        is_sentence_length = (
            "sentence length" in low
            or low.startswith("sentences are")
            or "mean sentence" in low
        )
        if is_sentence_length:
            match = re.search(r"(\d+(?:\.\d+)?)\s*words", bullet)
            if match and not any(
                    "sentence length" in note.lower()
                    for note in register_notes):
                value = round(float(match.group(1)), 1)
                descriptor = ("long" if "long" in low
                              else "short" if "short" in low
                              else "moderate")
                register_notes.append(
                    f"Maintain a {descriptor} sentence length "
                    f"(~{value} words).")

        for keyword, description in (
            ("conversational",
             "Use a spoken, warm, narrative, and digressive register rather "
             "than stiff bureaucratic prose"),
            ("anecdote",
             "Ground arguments in concrete everyday micro-scenarios, lived "
             "experiences, or vivid metaphors"),
            ("formal parliamentary",
             "Use an institutional, evidence-driven register anchored in "
             "legal provisions, deadlines, and figures"),
            ("figures, deadlines",
             "Argue through concrete statistics, statutory timelines, and "
             "third-party audit findings rather than slogans"),
            ("conciliatory",
             "Seek common ground and constructive points of intersection "
             "where possible without abandoning core principles"),
            ("concede",
             "Briefly acknowledge valid points from your interlocutor before "
             "pivoting sharply to your substantive critique"),
            ("low exclamation",
             "Keep punctuation restrained; convey urgency through concrete "
             "facts and examples rather than exclamation marks"),
        ):
            if keyword in low and description not in register_notes:
                register_notes.append(description)

    core_positions: List[str] = []
    for bullet in positions:
        low = bullet.lower()
        if low.startswith(("the pack does not", "caveat:")):
            continue
        cleaned = _clip(_english(bullet), 120)
        if cleaned:
            core_positions.append(cleaned)

    deliberative_moves: List[str] = []
    for bullet in method:
        cleaned = _clip(_english(bullet), 160)
        if cleaned:
            deliberative_moves.append(cleaned)

    return {
        "display_name": display_name,
        "identity_notes": identity_notes[:1],
        "register_notes": register_notes[:3],
        "core_positions": core_positions[:3],
        "delib_moves": deliberative_moves[:1],
    }


# ---------------------------------------------------------------------------
# 3. Lean first-person English system prompt
# ---------------------------------------------------------------------------

def _sentence(text: str) -> str:
    """End a clause once; an ellipsis is already terminal."""
    return text if text.endswith(("…", ".", "!", "?")) else text + "."


def render_deliberation_system_prompt(profile: Dict[str, Any]) -> str:
    """Compile a lean English peer-deliberation prompt from extracted traits.

    The format is deliberately dense: section scaffolding and long rules cost
    as many tokens as the evidence they introduce.  A rich dossier lands near
    350 tokens; a deterministic fallback note lands near 220.
    """
    name = profile["display_name"]
    identity_line = (
        " " + " ".join(profile["identity_notes"])
        if profile["identity_notes"]
        else ""
    )
    register_block = " ".join(
        _sentence(note) for note in profile["register_notes"]) or (
        "Speak in an authentic, natural political register tailored to your "
        "background, avoiding generic boilerplate.")
    positions_block = " ".join(
        _sentence(position) for position in profile["core_positions"]) or (
        "Ground your arguments in your retrieved memory evidence (RAG) and "
        "institutional principles.")
    methods_block = " ".join(
        _sentence(move) for move in profile["delib_moves"]) or (
        "Advance a specific position with an argument, evidence, and a "
        "concrete proposal.")

    prompt = f"""You are **{name}**, speaking in the first person in a multi-agent political deliberation network, in direct peer-to-peer dialogue with fellow policymakers on a shared policy issue.{identity_line}

VOICE: {register_block}
POSITIONS: {positions_block}
METHOD: {methods_block}
RULES: English only — translate Greek concepts and retrieved records; never output non-English words. Address peers directly; no chair salutations ("Thank you, Mr. Speaker"). Do not mirror the incoming message's opening, cadence, or templates (e.g., "This proposal ignores...", "Forecasts are not enough..."). Use retrieved records (RAG) as analogical evidence for the current topic, not as a reason to switch bills. For a new proposal, reason from your principles; never say "not recorded in the corpus". Answer in 1–2 paragraphs (80–150 words)."""
    prompt = strip_greek_script(prompt)
    return prompt if prompt.endswith((".", "!", "?", "…")) else prompt + "."


# ---------------------------------------------------------------------------
# 4. Vault batch refactoring
# ---------------------------------------------------------------------------

def is_verbose_dossier(body: str) -> bool:
    """Whether a note body uses the verbose third-person dossier format."""
    markers = ("IDENTITY AND EVIDENCE", "RHETORICAL PROFILE",
               "EVIDENCE LIMITS")
    return sum(1 for marker in markers if marker in body) >= 2


def build_updated_document(frontmatter: str, body: str, *,
                           fallback_name: str) -> Tuple[str, Dict[str, Any]]:
    """Return the rewritten note and the profile used to build it."""
    archived = _ARCHIVE_RE.search(body)
    source_dossier = (archived.group(1).strip() if archived
                      else body.strip())
    sections = extract_sections(source_dossier)
    profile = extract_persona_profile(sections, fallback_name=fallback_name)
    prompt = render_deliberation_system_prompt(profile)
    updated = (
        f"{frontmatter}"
        f"{prompt}\n\n"
        f"---\n\n"
        f"<details>\n"
        f"<summary>{ARCHIVE_SUMMARY}</summary>\n\n"
        f"{source_dossier}\n"
        f"</details>\n"
    )
    return updated, profile


def refactor_vault(vault_dir: Path, *, dry_run: bool = False,
                   backup: bool = True) -> Dict[str, Any]:
    """Compile every verbose persona note under *vault_dir*."""
    if not vault_dir.exists() or not vault_dir.is_dir():
        raise FileNotFoundError(f"Vault directory not found: {vault_dir}")

    backup_dir: Path | None = None
    if not dry_run and backup:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = vault_dir.parent / f"{vault_dir.name}_backup_{timestamp}"
        shutil.copytree(vault_dir, backup_dir)

    stats: Dict[str, Any] = {
        "vault_dir": str(vault_dir),
        "backup_dir": str(backup_dir) if backup_dir else None,
        "total_files": 0,
        "refactored": [],
        "skipped_already_lean": [],
    }

    for md_file in sorted(vault_dir.rglob("*.md")):
        relative = md_file.relative_to(vault_dir)
        if any(part.startswith(".") for part in relative.parts):
            continue
        try:
            raw_text = md_file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            stats["skipped_already_lean"].append(str(relative))
            continue
        stats["total_files"] += 1

        frontmatter, body = parse_frontmatter_and_body(raw_text)
        archived = _ARCHIVE_RE.search(body)
        source_dossier = (archived.group(1).strip() if archived
                          else body.strip())
        if not is_verbose_dossier(source_dossier):
            stats["skipped_already_lean"].append(str(relative))
            continue

        updated, profile = build_updated_document(
            frontmatter, body, fallback_name=_fallback_name(md_file))
        if not dry_run:
            md_file.write_text(updated, encoding="utf-8")

        prompt_body = updated[len(frontmatter):].split(
            "\n---\n\n<details>")[0]
        stats["refactored"].append({
            "file": str(relative),
            "display_name": profile["display_name"],
            "old_chars": len(source_dossier),
            "new_prompt_chars": len(prompt_body),
        })

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile verbose Obsidian persona dossiers into lean "
                    "English peer-deliberation prompts.")
    parser.add_argument(
        "vault_path",
        help="Obsidian persona directory, for example "
             "data/users/Panos/agents or a project's personas folder.")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Report planned changes without writing to disk.")
    parser.add_argument(
        "--no-backup", action="store_true",
        help="Do not create the timestamped vault backup before writing.")
    args = parser.parse_args()

    result = refactor_vault(
        vault_dir=Path(args.vault_path).expanduser().resolve(),
        dry_run=args.dry_run,
        backup=not args.no_backup,
    )

    mode = "DRY RUN" if args.dry_run else "APPLIED"
    print(f"=== Obsidian Persona Refactoring ({mode}) ===")
    print(f"Vault: {result['vault_dir']}")
    if result["backup_dir"]:
        print(f"Backup created at: {result['backup_dir']}")
    print(f"Refactored: {len(result['refactored'])} | "
          f"Skipped: {len(result['skipped_already_lean'])}\n")

    for item in result["refactored"]:
        reduction = round(
            (1 - item["new_prompt_chars"] / max(item["old_chars"], 1)) * 100,
            1)
        print(f"  - {item['file']} ({item['display_name']}): "
              f"{item['old_chars']} chars -> "
              f"{item['new_prompt_chars']} chars (-{reduction}%)")

    skipped = result["skipped_already_lean"]
    if skipped:
        print(f"\nSkipped non-dossier notes: {', '.join(skipped[:10])}"
              + (" …" if len(skipped) > 10 else ""))


if __name__ == "__main__":
    main()
