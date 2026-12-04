#!/usr/bin/env python3
"""Build a time-aware MP party affiliation table for the corpus.

Sources (all public):

* ``data/parliament_corpus/external/greparl/all_members_activity.csv``
  — Dritsa et al., Greek Parliament Proceedings, CC BY 4.0, 1989–2020.
* ``ParlaMint-GR.TEI/ParlaMint-GR-listPerson.xml``
  — ParlaMint-GR 4.1, CLARIN.SI, CC BY 4.0, 2015–2022.
* ``data/parliament_corpus/external/k_period_members.csv``
  — current K' period composition scraped from the Hellenic Parliament.

The output is a JSON table keyed by corpus ``author_id`` with date intervals.
Speaker matching is deliberately conservative: surname + first name must
match, and duplicate name variants map to all matching author ids. A later
build step assigns the party that covers each speech's sitting date.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_ROOT = PROJECT_ROOT / "data" / "parliament_corpus"
EXTERNAL = CORPUS_ROOT / "external"
DEFAULT_OUT = CORPUS_ROOT / "search" / "party_affiliations.json"

_LATIN_LOOKALIKES = str.maketrans({
    "a": "α", "b": "β", "e": "ε", "z": "ζ", "h": "η", "i": "ι",
    "k": "κ", "m": "μ", "n": "ν", "o": "ο", "p": "ρ", "t": "τ",
    "u": "υ", "x": "χ", "y": "υ",
})
_PARTY_MAP = {
    # greparl folded labels
    "νεα δημοκρατια": ("nd", "Νέα Δημοκρατία"),
    "νδ": ("nd", "Νέα Δημοκρατία"),
    "πανελληνιο σοσιαλιστικο κινημα": (
        "pasok-kinal", "ΠΑΣΟΚ – Κίνημα Αλλαγής"),
    "κινημα αλλαγης": ("pasok-kinal", "ΠΑΣΟΚ – Κίνημα Αλλαγής"),
    "δημοκρατικη συμπαραταξη (πανελληνιο σοσιαλιστικο κινημα - δημοκρατικη αριστερα)": (
        "pasok-kinal", "ΠΑΣΟΚ – Κίνημα Αλλαγής"),
    "συνασπισμος ριζοσπαστικης αριστερας": (
        "syriza", "ΣΥΡΙΖΑ – Προοδευτική Συμμαχία"),
    "συριζα": ("syriza", "ΣΥΡΙΖΑ – Προοδευτική Συμμαχία"),
    "κομμουνιστικο κομμα ελλαδας": (
        "kke", "Κομμουνιστικό Κόμμα Ελλάδας"),
    "λαικος συνδεσμος - χρυση αυγη": ("xa", "Χρυσή Αυγή"),
    "ανεξαρτητοι ελληνες - πανος καμμενος": (
        "anel", "Ανεξάρτητοι Έλληνες"),
    "ανεξαρτητοι ελληνες εθνικη πατριωτικη δημοκρατικη συμμαχια": (
        "anel", "Ανεξάρτητοι Έλληνες"),
    "δημοκρατικη αριστερα": ("dimar", "Δημοκρατική Αριστερά"),
    "το ποταμι": ("potami", "Το Ποτάμι"),
    "λαικη ενοτητα": ("lae", "Λαϊκή Ενότητα"),
    "ελληνικη λυση - κυριακος βελοπουλος": (
        "el", "Ελληνική Λύση"),
    "ενωση κεντρωων": ("ek", "Ένωση Κεντρώων"),
    "μετωπο ευρωπαϊκης ρεαλιστικης ανυπακοης (μερα25)": (
        "mera25", "ΜέΡΑ25"),
    "ανεξαρτητοι (εκτος κομματος)": ("independent", "Ανεξάρτητοι"),
    "ανεξαρτητοι δημοκρατικοι βουλευτες": (
        "independent", "Ανεξάρτητοι"),
    "ανεξαρτητοι": ("independent", "Ανεξάρτητοι"),
    "ανεξαρτητοι ελληνες": ("independent", "Ανεξάρτητοι"),
    # ParlaMint party ids (folded differently from their display names)
    "συριζα": ("syriza", "ΣΥΡΙΖΑ – Προοδευτική Συμμαχία"),
    "νδ": ("nd", "Νέα Δημοκρατία"),
    "kke": ("kke", "Κομμουνιστικό Κόμμα Ελλάδας"),
    "χ_α": ("xa", "Χρυσή Αυγή"),
    "το_ποταμι": ("potami", "Το Ποτάμι"),
    "λα_ε": ("lae", "Λαϊκή Ενότητα"),
    "κιναλ": ("pasok-kinal", "ΠΑΣΟΚ – Κίνημα Αλλαγής"),
    "ανελ": ("anel", "Ανεξάρτητοι Έλληνες"),
    "δησυ": ("disy", "Δημοκρατική Συμπαράταξη"),
    "πασοκ": ("pasok-kinal", "ΠΑΣΟΚ – Κίνημα Αλλαγής"),
    "ε_λ": ("el", "Ελληνική Λύση"),
    "ε_κ": ("ek", "Ένωση Κεντρώων"),
    "μερα25": ("mera25", "ΜέΡΑ25"),
    "δημαρ": ("dimar", "Δημοκρατική Αριστερά"),
    # current K' composition
    "νεα δημοκρατια": ("nd", "Νέα Δημοκρατία"),
    "πασοκ-κινημα αλλαγης": (
        "pasok-kinal", "ΠΑΣΟΚ – Κίνημα Αλλαγής"),
    "κομμουνιστικο κομμα ελλαδας": (
        "kke", "Κομμουνιστικό Κόμμα Ελλάδας"),
    "συνασπισμος ριζοσπαστικης αριστερας - προοδευτικη συμμαχια": (
        "syriza", "ΣΥΡΙΖΑ – Προοδευτική Συμμαχία"),
    "ελληνικη λυση - κυριακος βελοπουλος": (
        "el", "Ελληνική Λύση"),
    "δημοκρατικο πατριωτικο κινημα \"νικη\"": ("niki", "ΝΙΚΗ"),
    "δημοκρατικο πατριωτικο κινημα νικη": ("niki", "ΝΙΚΗ"),
    "πλευση ελευθεριας-ζωη κωνσταντοπουλου": (
        "plefsi", "Πλεύση Ελευθερίας"),
    "ανεξαρτητοι": ("independent", "Ανεξάρτητοι"),
    # newer groups that may appear in future rosters
    "νεα αριστερα": ("new-left", "Νέα Αριστερά"),
    "σπαρτιατες": ("spartiates", "Σπαρτιάτες"),
}


def fold(value: str) -> str:
    text = unicodedata.normalize("NFD", str(value or "").casefold())
    text = "".join(char for char in text
                   if not unicodedata.combining(char))
    text = text.replace("ς", "σ")
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def match_fold(value: str) -> str:
    folded = fold(value)
    # Repair the Latin lookalikes that occur in some extracted Greek names.
    if any("Ͱ" <= char <= "Ͽ" for char in folded):
        return folded.translate(_LATIN_LOOKALIKES)
    return folded


_PARTY_LOOKUP = {fold(key): value for key, value in _PARTY_MAP.items()}
_GIVEN_ALIASES = {
    "αλεξησ": "αλεξιοσ",
    "γιωργοσ": "γεωργιοσ",
    "κωστασ": "κωνσταντινοσ",
    "κωσταντινοσ": "κωνσταντινοσ",
    "νικοσ": "νικολαοσ",
    "νικολασ": "νικολαοσ",
    "θανασησ": "αθανασιοσ",
    "βαγγελησ": "ευαγγελοσ",
    "δημητρησ": "δημητριοσ",
    "πανοσ": "παναγιωτησ",
    "μακησ": "μαυρουδησ",
    "μιμησ": "δημοσθενησ",
}


def clean_party(raw: str) -> Optional[Tuple[str, str]]:
    key = fold(raw)
    if not key or key in {"εξωκοινοβουλευτικοσ", "εξωκοινοβουλευτικοσ"}:
        return None
    mapped = _PARTY_LOOKUP.get(fold(raw))
    if mapped:
        return mapped
    # Keep an unknown label rather than silently dropping it, but give it a
    # stable slug so the API can filter it.
    label = " ".join(str(raw or "").split())
    if not label:
        return None
    slug = re.sub(r"[^a-z0-9]+", "-", key).strip("-")[:48] or "other"
    return slug, label


@dataclass(frozen=True)
class ExternalRecord:
    source: str
    name: str
    start: str
    end: str
    party: str


def _parlamint_end(start: str) -> str:
    if start <= "2015-08-28":
        return "2015-08-28"
    if start <= "2019-06-11":
        return "2019-06-11"
    return "2023-07-02"


def load_greparl(path: Path) -> List[ExternalRecord]:
    records: List[ExternalRecord] = []
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            party = clean_party(row.get("political_party", ""))
            if party is None:
                continue
            start = (row.get("member_start_date") or "").strip()
            end = (row.get("member_end_date") or "").strip()
            name = (row.get("member_name") or "").strip()
            if start and end and name:
                records.append(ExternalRecord(
                    "greparl", name, start, end, row["political_party"]))
    return records


def _tag(element: ET.Element, name: str) -> str:
    return element.findtext(
        f"{{http://www.tei-c.org/ns/1.0}}{name}", default="") or ""


def load_parlamint(path: Path) -> List[ExternalRecord]:
    root = ET.parse(path).getroot()
    ns = {"t": "http://www.tei-c.org/ns/1.0"}
    records: List[ExternalRecord] = []
    for person in root.findall("t:person", ns):
        pers = person.find("t:persName", ns)
        if pers is None:
            continue
        surname = _tag(pers, "surname")
        forename = _tag(pers, "forename")
        name = f"{surname} {forename}".strip()
        for affiliation in person.findall("t:affiliation", ns):
            if affiliation.attrib.get("role") != "member":
                continue
            ref = affiliation.attrib.get("ref", "")
            if not ref.startswith("#party."):
                continue
            party = clean_party(ref[7:])
            if party is None:
                continue
            start = affiliation.attrib.get("from", "").strip()
            if not start:
                continue
            end = affiliation.attrib.get("to", "").strip() or _parlamint_end(start)
            records.append(ExternalRecord(
                "parlamint", name, start, end, ref[7:]))
    return records


def load_k_period(path: Path) -> List[ExternalRecord]:
    records: List[ExternalRecord] = []
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            party = clean_party(row.get("party", ""))
            name = (row.get("member_name") or "").strip()
            if party is None or not name:
                continue
            records.append(ExternalRecord(
                "k_period", name, "2023-07-03", "2026-12-31",
                row["party"]))
    return records


def load_authors(path: Path) -> Dict[str, List[str]]:
    authors: Dict[str, List[str]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            author_id = str(row.get("author_id") or "").strip()
            if not author_id:
                continue
            names = {
                match_fold(row.get("display_name") or ""),
                match_fold(row.get("normalized_name") or ""),
            }
            names.update(match_fold(value)
                         for value in (row.get("aliases") or []))
            authors[author_id] = sorted(name for name in names if name)
    return authors


def _given_key(token: str) -> str:
    token = match_fold(token)
    return _GIVEN_ALIASES.get(token, token)


def _given_match(left: str, right: str) -> bool:
    if left == right:
        return True
    left_key, right_key = _given_key(left), _given_key(right)
    if left_key == right_key:
        return True
    if len(left_key) >= 4 and len(right_key) >= 4 \
            and left_key[:4] == right_key[:4]:
        return True
    return difflib.SequenceMatcher(None, left_key,
                                   right_key).ratio() >= 0.78


def _match_scores(external_name: str, author_names: Sequence[str]
                  ) -> int:
    tokens = match_fold(external_name).split()
    if len(tokens) < 2:
        return 0
    # Official rosters use "SURNAME FATHER FIRST"; the corpus may use
    # "FIRST SURNAME" or a nickname. Match on surname plus any given-name
    # token, allowing the common formal/informal pairs (Αλέξης/Αλέξιος,
    # Γιώργος/Γεώργιος, Κώστας/Κωνσταντίνος) to share an affiliation.
    surname = tokens[0]
    external_given = set(tokens[1:])
    best = 0
    for name in author_names:
        parts = name.split()
        if len(parts) < 2 or surname not in parts:
            continue
        author_given = set(parts) - {surname}
        exact = bool(external_given.intersection(author_given))
        variant = any(
            _given_match(left, right)
            for left in external_given
            for right in author_given
        )
        if exact:
            best = max(best, 100)
        elif variant:
            best = max(best, 90)
    return best


def match_authors(authors: Dict[str, List[str]],
                  records: Iterable[ExternalRecord]
                  ) -> Dict[str, List[ExternalRecord]]:
    surname_index: Dict[str, List[str]] = defaultdict(list)
    for author_id, names in authors.items():
        for name in names:
            parts = name.split()
            if len(parts) < 2:
                continue
            for token in set(parts):
                surname_index[token].append(author_id)

    matched: Dict[str, List[ExternalRecord]] = defaultdict(list)
    for record in records:
        tokens = match_fold(record.name).split()
        if len(tokens) < 2:
            continue
        candidates = set(surname_index.get(tokens[0], ()))
        candidates.update(surname_index.get(tokens[-1], ()))
        scored = []
        for author_id in candidates:
            score = _match_scores(record.name, authors[author_id])
            if score:
                scored.append((score, author_id))
        if not scored:
            continue
        top = max(score for score, _ in scored)
        if top < 90:
            continue
        # Include same-surname given-name variants (Αλέξης/Αλέξιος,
        # Κώστας/Κωνσταντίνος); this is how the corpus's duplicate
        # author ids for one person inherit the same party interval.
        for score, author_id in scored:
            if score >= 90:
                matched[author_id].append(record)
    return matched


def build(authors_path: Path, greparl_path: Path, parlamint_path: Path,
          k_period_path: Path, out_path: Path,
          chunks_path: Optional[Path] = None) -> Dict[str, Any]:
    authors = load_authors(authors_path)
    records = (load_greparl(greparl_path)
               + load_parlamint(parlamint_path)
               + load_k_period(k_period_path))
    matched = match_authors(authors, records)
    output: Dict[str, Any] = {}
    source_counts: Counter = Counter()
    for author_id, affs in matched.items():
        intervals = []
        for record in affs:
            party = clean_party(record.party)
            if party is None:
                continue
            party_id, label = party
            intervals.append({
                "from": record.start,
                "to": record.end,
                "party_id": party_id,
                "party": label,
                "source": record.source,
            })
            source_counts[record.source] += 1
        if intervals:
            intervals.sort(key=lambda row: (
                row["from"], row["to"], row["source"]))
            output[author_id] = {
                "names": authors.get(author_id, []),
                "intervals": intervals,
            }
    stats: Dict[str, Any] = {
        "schema_version": "party-affiliations-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "sources": {
            "greparl": str(greparl_path),
            "parlamint": str(parlamint_path),
            "k_period": str(k_period_path),
        },
        "source_records": dict(source_counts),
        "authors": len(output),
        "external_records": len(records),
    }
    if chunks_path and chunks_path.is_file():
        stats["coverage"] = _coverage(chunks_path, output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_name(f".{out_path.name}.tmp")
    temporary.write_text(
        json.dumps({"stats": stats, "authors": output},
                   ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    temporary.replace(out_path)
    return {"ok": True, "path": str(out_path), "stats": stats}


def _party_at(intervals: Sequence[Dict[str, Any]], date: str
              ) -> Optional[Dict[str, Any]]:
    if not date:
        return None
    eligible = [
        row for row in intervals
        if row["from"] <= date <= row["to"]
    ]
    priority = {"k_period": 3, "parlamint": 2, "greparl": 1}
    if eligible:
        # K' current composition wins after the 2023 term starts; otherwise
        # prefer the more precise ParlaMint row, then greparl.
        eligible.sort(key=lambda row: (
            priority.get(row["source"], 0), row["from"]), reverse=True)
        return eligible[0]
    # ParlaMint's person table occasionally omits a later party row for an
    # MP who remained in the 2019 term (Tsipras is one case). Carry the last
    # known affiliation to the end of that term, but never into the K' term:
    # the current composition is the authoritative source there.
    if date >= "2019-07-07" and date < "2023-07-03":
        prior = [
            row for row in intervals
            if row["to"] < date and row["to"] >= "2019-06-11"
        ]
        if prior:
            prior.sort(key=lambda row: (
                row["to"], row["from"],
                priority.get(row["source"], 0)), reverse=True)
            return prior[0]
    return None


def _coverage(chunks_path: Path,
              output: Dict[str, Any]) -> Dict[str, Any]:
    by_year: Counter = Counter()
    with_party: Counter = Counter()
    total = 0
    with chunks_path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            metadata = row.get("metadata") or {}
            author_id = str(metadata.get("speaker_id") or "")
            date = str(metadata.get("session_date") or "")
            year = date[:4] or "unknown"
            total += 1
            by_year[year] += 1
            author = output.get(author_id)
            if author and _party_at(author["intervals"], date):
                with_party[year] += 1
    return {
        "chunks": total,
        "chunks_with_party": sum(with_party.values()),
        "by_year": {
            year: {
                "chunks": by_year[year],
                "with_party": with_party[year],
                "percent": round(
                    100.0 * with_party[year] / by_year[year], 1)
                if by_year[year] else 0.0,
            }
            for year in sorted(by_year)
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authors", type=Path,
                        default=CORPUS_ROOT / "exports" / "authors.jsonl")
    parser.add_argument(
        "--greparl", type=Path,
        default=EXTERNAL / "greparl" / "all_members_activity.csv")
    parser.add_argument(
        "--parlamint", type=Path,
        default=EXTERNAL / "ParlaMint-GR.TEI"
                / "ParlaMint-GR-listPerson.xml")
    parser.add_argument(
        "--k-period", type=Path,
        default=EXTERNAL / "k_period_members.csv")
    parser.add_argument("--chunks", type=Path,
                        default=CORPUS_ROOT / "exports" / "rag"
                        / "chunks.jsonl")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = build(args.authors, args.greparl, args.parlamint,
                       args.k_period, args.out, args.chunks)
    except Exception as exc:  # noqa: BLE001 — CLI reports a clean failure
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                         ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
