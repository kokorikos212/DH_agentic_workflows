"""Speaker headers, roles and canonical author identities.

Official *praktika* do not use a fixed record format. The same person may
appear as ``ΠΡΟΕΔΡΕΥΩΝ (Νικήτας Κακλαμάνης)``, as a bare uppercase name
followed by a colon, or (in a broken PDF line) as a name split across three
lines. The parser therefore captures a broad prefix, validates it, and only
then decides whether it is a person, a presiding officer or a collective
speaker. Ambiguity is surfaced, never silently merged.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

GREEK_UPPER = "Α-ΩΆΈΉΊΌΎΏΪΫ"
GREEK_LOWER = "α-ωάέήίόύώϊϋΐΰς"
_UPPER_START_RE = re.compile(rf"^[{GREEK_UPPER}A-Z]")
_HEADER_RE = re.compile(
    rf"^\s*(?P<prefix>[{GREEK_UPPER}A-Z][^:：]{{1,180}}?)\s*[:：]\s*"
    r"(?P<body>.*)$")
_TITLE_RE = re.compile(
    r"^(?P<title>ΑΝΑΠΛΗΡΩΤΗΣ\s+ΠΡΟΕΔΡΟΣ|ΑΝΤΙΠΡΟΕΔΡΟΣ|ΠΡΟΕΔΡΕΥΩΝ|"
    r"ΠΡΟΕΔΡΟΥΣΑ|ΠΡΟΕΔΡΟΣ|Ο\s+ΠΡΟΕΔΡΟΣ|Η\s+ΠΡΟΕΔΡΟΣ)\b",
    re.IGNORECASE)
_PAREN_RE = re.compile(r"\(([^()]*)\)")
_ROLE_WORDS = (
    "ΥΠΟΥΡΓ", "ΒΟΥΛΕΥΤ", "ΓΕΝΙΚ", "ΑΝΑΠΛΗΡΩΤ", "ΕΙΣΗΓΗΤ", "ΓΡΑΜΜΑΤΕ",
    "ΠΡΟΕΔΡ", "ΑΡΧΗΓ", "ΕΚΠΡΟΣΩΠ", "ΚΟΙΝΟΒΟΥΛΕΥΤΙΚ", "ΔΙΟΙΚΗΤ",
    "ΕΠΙΤΡΟΠ", "ΣΥΝΤΟΝΙΣΤ", "ΚΑΘΗΓΗΤ", "ΔΙΚΗΓΟΡ",
)
_PARTY_WORDS = (
    "ΣΥΡΙΖΑ", "ΝΕΑ ΔΗΜΟΚΡΑΤΙΑ", "ΝΔ", "ΠΑΣΟΚ", "ΚΙΝΑΛ", "ΚΚΕ", "ΑΝΕΛ",
    "ΧΡΥΣΗ ΑΥΓΗ", "ΕΛΛΗΝΙΚΗ ΛΥΣΗ", "ΜΕΡΑ25", "ΠΟΤΑΜΙ", "ΔΗΣΥ", "ΝΙΚΗ",
    "ΣΠΑΡΤΙΑΤΕΣ", "ΠΛΕΥΣΗ", "ΚΙΔΗΣΟ", "ΕΝΩΣΗ ΚΕΝΤΡΩΩΝ", "ΑΝΤΑΡΣΥΑ",
)
_COLLECTIVE_PREFIXES = (
    "ΟΛΟΙ ΟΙ ΒΟΥΛΕΥΤΕΣ", "ΟΙ ΒΟΥΛΕΥΤΕΣ", "ΒΟΥΛΕΥΤΕΣ", "ΟΛΟΙ",
    "ΚΟΙΝΟΒΟΥΛΕΥΤΙΚΗ ΟΜΑΔΑ", "Η ΚΥΒΕΡΝΗΣΗ", "ΟΙ ΥΠΟΥΡΓΟΙ",
    "Η ΑΞΙΩΜΑΤΙΚΗ ΑΝΤΙΠΟΛΙΤΕΥΣΗ", "ΑΞΙΩΜΑΤΙΚΗ ΑΝΤΙΠΟΛΙΤΕΥΣΗ",
    "ΤΟ ΚΟΜΜΑ", "ΟΜΑΔΑ",
)
_NON_SPEAKER_PREFIXES = {
    "ΘΕΜΑ", "ΘΕΜΑΤΑ", "ΣΗΜΕΙΩΣΗ", "ΠΑΡΑΤΗΡΗΣΗ", "ΑΠΑΝΤΗΣΗ", "ΕΡΩΤΗΣΗ",
    "ΨΗΦΟΦΟΡΙΑ", "ΟΝΟΜΑΣΤΙΚΗ", "ΑΚΡΟΑΣΗ", "ΔΙΑΚΟΠΗ", "ΣΥΝΕΧΙΣΗ",
    "ΗΜΕΡΗΣΙΑ", "ΔΙΑΤΑΞΗ", "ΠΙΝΑΚΑΣ", "ΑΝΑΚΟΙΝΩΣΗ", "ΑΝΑΚΟΙΝΩΝΟΝΤΑΙ",
    "ΠΡΑΚΤΙΚΑ", "ΣΥΝΕΔΡΙΑΣΗ", "ΠΕΡΙΟΔΟΣ", "ΣΥΝΟΔΟΣ", "ΑΡΘΡΟ",
    "ΠΑΡΑΓΡΑΦΟΣ", "ΕΙΣΗΓΗΣΗ", "ΕΚΘΕΣΗ", "ΠΡΟΤΑΣΗ", "ΝΟΜΟΣΧΕΔΙΟ",
    "ΚΑΤΑΘΕΣΗ", "ΕΠΙΚΑΙΡΗ", "ΕΠΕΡΩΤΗΣΗ", "ΑΠΟΦΑΣΗ", "ΨΗΦΙΣΜΑ",
    "ΑΠΟΣΠΑΣΜΑ", "ΕΓΓΡΑΦΟ", "ΠΡΟΣΚΛΗΣΗ", "ΓΕΝΙΚΑ", "ΕΙΔΙΚΑ",
    "ΑΛΛΑΓΗ", "ΣΕΛΙΔΑΣ", "ΣΕΛΙΔΑ", "ΣΕΛΙΔΟΔΕΙΚΤΗΣ",
}
_PROCEDURAL_HINTS = (
    "ΤΟΝ ΛΟΓΟ", "ΕΧΕΤΕ ΤΟΝ ΛΟΓΟ", "ΟΡΙΣΤΕ", "ΕΥΧΑΡΙΣΤΩ", "ΣΥΝΕΧΙΣΤΕ",
    "ΚΥΡΙΕ ΠΡΟΕΔΡΕ", "ΚΥΡΙΑ ΠΡΟΕΔΡΕ", "ΚΥΡΙΕΣ ΚΑΙ ΚΥΡΙΟΙ",
)
#: Common all-caps sentence starts. They pass the uppercase test but are not
#: names, so they must never begin a header fragment.
_SENTENCE_STARTS = {
    "ΚΥΡΙΕ", "ΚΥΡΙΑ", "ΚΥΡΙΟΙ", "ΚΥΡΙΕΣ", "ΟΡΙΣΤΕ", "ΕΥΧΑΡΙΣΤΩ",
    "ΣΥΝΕΧΙΣΤΕ", "ΠΑΡΑΚΑΛΩ", "ΘΕΛΩ", "ΘΕΛΟΥΜΕ", "ΕΧΕΤΕ", "ΕΧΟΥΜΕ",
    "ΤΟΝ", "ΤΗΝ", "ΤΟ", "Ο", "Η", "ΟΙ", "ΤΑ", "ΤΟΥΣ", "ΤΙΣ", "ΜΕ",
    "ΣΕ", "ΓΙΑ", "ΚΑΙ", "ΑΛΛΑ", "ΟΜΩΣ", "ΕΠΙΣΗΣ", "ΔΗΛΑΔΗ", "ΝΑΙ",
    "ΟΧΙ", "ΠΡΕΠΕΙ", "ΜΠΟΡΕΙ", "ΕΙΝΑΙ", "ΗΤΑΝ", "ΑΥΤΟ", "ΑΥΤΗ",
    "ΑΥΤΟΙ", "ΟΤΑΝ", "ΟΠΩΣ", "ΟΠΟΙΟΣ", "ΚΑΘΕ", "ΠΟΛΥ", "ΛΙΓΟ",
    "ΑΛΛΑΓΗ", "ΣΕΛΙΔΑΣ", "ΣΕΛΙΔΑ", "ΣΕΛΙΔΟΔΕΙΚΤΗΣ",
}
_HEADING_WORDS = {
    "ΑΠΑΝΤΗΣΕΙΣ", "ΕΡΩΤΗΣΕΙΣ", "ΕΠΕΡΩΤΗΣΕΙΣ", "ΕΙΔΙΚΑ", "ΓΕΝΙΚΑ",
    "ΝΟΜΟΘΕΤΙΚΗ", "ΘΕΜΑΤΑ", "ΣΥΖΗΤΗΣΗ", "ΚΑΤΑΘΕΣΗ", "ΨΗΦΟΦΟΡΙΑ",
    "ΑΝΑΚΟΙΝΩΣΕΙΣ", "ΑΝΑΚΟΙΝΩΣΗ", "ΠΡΟΗΜΕΡΗΣΙΑ", "ΗΜΕΡΗΣΙΑ",
    "ΔΙΑΤΑΞΗ", "ΕΠΙΚΑΙΡΕΣ", "ΕΠΙΚΑΙΡΗ", "ΠΡΟΣΩΠΙΚΟ", "ΔΙΑΔΙΚΑΣΤΙΚΟ",
    "ΚΑΝΟΝΙΣΜΟΣ", "ΑΡΘΡΑ", "ΑΡΘΡΟ", "ΤΡΟΠΟΛΟΓΙΕΣ", "ΣΧΕΔΙΟ",
    "ΝΟΜΟΣΧΕΔΙΟ", "ΕΚΘΕΣΗ", "ΕΙΣΗΓΗΣΗ", "ΠΡΟΤΑΣΗ", "ΑΠΟΦΑΣΗ",
    "ΟΝΟΜΑΣΤΙΚΗ", "ΕΠΙΚΥΡΩΣΗ", "ΚΥΡΩΣΗ", "ΣΥΝΕΧΙΣΗ", "ΔΙΑΚΟΠΗ",
}
_TITLE_DISPLAY = {
    "ΠΡΟΕΔΡΟΣ": "Πρόεδρος",
    "ΠΡΟΕΔΡΕΥΩΝ": "Προεδρεύων",
    "ΠΡΟΕΔΡΟΥΣΑ": "Προεδρούσα",
    "ΑΝΤΙΠΡΟΕΔΡΟΣ": "Αντιπρόεδρος",
    "ΑΝΑΠΛΗΡΩΤΗΣ ΠΡΟΕΔΡΟΣ": "Αναπληρωτής Πρόεδρος",
    "Ο ΠΡΟΕΔΡΟΣ": "Ο Πρόεδρος",
    "Η ΠΡΟΕΔΡΟΣ": "Η Πρόεδρος",
}


@dataclass(frozen=True)
class SpeakerHeader:
    """A validated header line and its parsed identity."""

    prefix: str
    name_raw: str
    name: str
    speaker_key: str
    author_id: str
    role: str = ""
    party: str = ""
    alias: str = ""
    is_presiding: bool = False
    speaker_type: str = "person"
    body: str = ""


def fold_name(value: str) -> str:
    """Accent-fold, lowercase and punctuation-normalize a Greek name."""
    text = unicodedata.normalize("NFD", str(value or ""))
    text = "".join(char for char in text
                   if unicodedata.category(char) != "Mn")
    text = text.replace("ς", "σ").lower()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def author_id_for(speaker_key: str) -> str:
    """Return a stable, ASCII author identifier for a canonical key."""
    key = (speaker_key or "").strip()
    if len(key) < 3:
        return ""
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    return f"grpar-{digest}"


def _strip_parentheticals(value: str) -> str:
    return re.sub(r"\s+", " ", _PAREN_RE.sub(" ", value or "")).strip(" ,-")


def _join_role_hyphenation(value: str) -> str:
    """Join a role split as ``Διοικητι- κής`` by PDF line wrapping."""
    text = re.sub(r"([α-ωά-ώ])-\s+([α-ωά-ώ])", r"\1\2", value or "")
    return " ".join(text.split())


def _has_lowercase(value: str) -> bool:
    return any(unicodedata.category(char) == "Ll" for char in value or "")


def _is_collective(name: str) -> bool:
    upper = " ".join((name or "").upper().split())
    return any(upper == prefix or upper.startswith(prefix + " ")
               for prefix in _COLLECTIVE_PREFIXES)


def _classify_parentheticals(
        parentheticals: Iterable[str]) -> Tuple[str, str, str]:
    """Return ``(role, party, alias)`` from a header's parentheses."""
    cleaned = [" ".join((content or "").split())
               for content in parentheticals]
    cleaned = [content for content in cleaned if content]
    role = next(
        (content for content in cleaned
         if any(word in content.upper() for word in _ROLE_WORDS)), "")
    party = next(
        (content for content in cleaned
         if content != role
         and any(word in content.upper() for word in _PARTY_WORDS)), "")
    alias = next(
        (content for content in cleaned
         if content not in (role, party)
         and len(content) <= 12 and " " not in content), "")
    return role, party, alias


def _title_case(name: str) -> str:
    """Turn an uppercase Greek name into a readable display name."""
    text = " ".join((name or "").split())
    if not text:
        return ""
    if not text.isupper():
        return text
    pieces: List[str] = []
    for token in text.split(" "):
        if "-" in token:
            pieces.append("-".join(
                part.capitalize() for part in token.split("-") if part))
        else:
            pieces.append(token.capitalize())
    return " ".join(piece for piece in pieces if piece)


def _looks_like_heading(name: str) -> bool:
    """Whether an uppercase prefix is an agenda/section heading, not a name.

    Handles both ``ΑΠΑΝΤΗΣΕΙΣ ΥΠΟΥΡΓΩΝ`` and numbered headings such as
    ``Β. ΑΠΑΝΤΗΣΕΙΣ ΥΠΟΥΡΓΩΝ ΣΕ ΕΡΩΤΗΣΕΙΣ ΒΟΥΛΕΥΤΩΝ``. A single-letter
    initial is allowed only when the following token is a plausible surname.
    """
    tokens = [token for token in re.split(r"[\s,.\-]+", name.upper())
              if token]
    if not tokens:
        return True
    if any(token in _HEADING_WORDS for token in tokens[:4]):
        return True
    if len(tokens[0]) == 1 and tokens[0] in "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ":
        return len(tokens) < 2
    return False


def parse_speaker_header(line: str) -> Optional[SpeakerHeader]:
    """Parse one logical line as a speaker header, or return ``None``.

    ``line`` must already be assembled (split headers joined). The prefix is
    validated as an uppercase name, a presiding title or a collective label;
    labels such as ``ΘΕΜΑ:`` or ``ΨΗΦΟΦΟΡΙΑ:`` are rejected.
    """
    match = _HEADER_RE.match((line or "").strip())
    if not match:
        return None
    prefix = " ".join(match.group("prefix").split())
    body = match.group("body") or ""
    if not prefix:
        return None

    title_match = _TITLE_RE.match(prefix)
    if title_match:
        title = " ".join(title_match.group("title").split())
        rest = prefix[title_match.end():].strip(" ,-")
        parentheticals = _PAREN_RE.findall(rest)
        person = parentheticals[0] if parentheticals else (
            _strip_parentheticals(rest))
        rest_words = rest.upper().split()
        if person and any(word in ("ΤΗΣ", "ΤΟΥ", "ΤΩΝ")
                          for word in rest_words):
            person = ""
        role = _TITLE_DISPLAY.get(title.upper(), title.title())
        if person:
            name_raw = person
            speaker_type = "person"
        else:
            name_raw = title.title()
            speaker_type = "presiding"
        name = _title_case(name_raw)
        key = fold_name(name)
        return SpeakerHeader(
            prefix=prefix,
            name_raw=name_raw,
            name=name,
            speaker_key=key,
            author_id=(author_id_for(key)
                       if speaker_type == "person" else ""),
            role=role,
            is_presiding=True,
            speaker_type=speaker_type,
            body=body,
        )

    parentheticals = _PAREN_RE.findall(prefix)
    name_raw = _strip_parentheticals(prefix)
    if not name_raw or len(name_raw) > 80:
        return None
    if _looks_like_heading(name_raw):
        return None
    if _has_lowercase(name_raw):
        return None
    if any(mark in name_raw for mark in ";!?"):
        return None
    first_token = re.split(r"[\s,]+", name_raw)[0].strip(".-")
    if first_token.upper() in _NON_SPEAKER_PREFIXES:
        return None
    if first_token.upper() in _SENTENCE_STARTS:
        return None
    if len(name_raw.split()) > 8:
        return None
    if len(first_token) < 2 and not parentheticals:
        return None

    role, party, alias = _classify_parentheticals(parentheticals)
    role = _join_role_hyphenation(role)
    party = _join_role_hyphenation(party)
    collective = _is_collective(name_raw)
    name = _title_case(name_raw)
    key = fold_name(name)
    if collective:
        key = f"collective {key}".strip()
    return SpeakerHeader(
        prefix=prefix,
        name_raw=name_raw,
        name=name,
        speaker_key=key,
        author_id=author_id_for(key),
        role=role,
        party=party,
        alias=alias,
        is_presiding=False,
        speaker_type="collective" if collective else "person",
        body=body,
    )


def header_like(line: str) -> bool:
    """Whether ``line`` parses as a speaker header."""
    return parse_speaker_header(line) is not None


def looks_like_header_start(line: str) -> bool:
    """Whether a line is a plausible fragment of a split header."""
    text = (line or "").strip()
    if not text or not _UPPER_START_RE.match(text):
        return False
    if ":" in text or "：" in text:
        return False
    if len(text) > 180:
        return False
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return False
    first_token = re.split(r"[\s,]+", text)[0].strip(".-")
    if first_token.upper() in _SENTENCE_STARTS:
        return False
    if _looks_like_heading(text):
        return False
    if len(text.split()) > 8:
        return False
    return (text.count("(") > text.count(")")
            or text.endswith("-")
            or text.isupper()
            or text.endswith("("))


def assemble_header_lines(lines: Iterable[str],
                          *, max_join: int = 3) -> List[str]:
    """Join headers broken across lines by PDF/DOC extraction.

    Joining only happens when the current line is a plausible header start
    and the joined candidate remains under ``max_join`` lines. Ordinary body
    lines are therefore never merged with the next paragraph.
    """
    source = [str(line) for line in lines]
    output: List[str] = []
    index = 0
    while index < len(source):
        current = source[index].rstrip()
        if (looks_like_header_start(current)
                and index + 1 < len(source)):
            candidate = current
            joined = 1
            for offset in range(1, max_join):
                if index + offset >= len(source):
                    break
                candidate = f"{candidate} {source[index + offset].strip()}"
                joined += 1
                if header_like(candidate):
                    break
            if header_like(candidate):
                output.append(candidate)
                index += joined
                continue
        output.append(current)
        index += 1
    return output


def is_procedural_text(text: str) -> bool:
    """Whether a short turn is parliamentary procedure, not a position."""
    normalized = " ".join((text or "").upper().split())
    if not normalized:
        return True
    if len(normalized) < 120:
        return True
    return any(hint in normalized for hint in _PROCEDURAL_HINTS)
