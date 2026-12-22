"""Reverse-Question Framing primitives for the answer_reframing_pipeline.

This module is the pure core of the answer_reframing_pipeline subsystem:
schemas, role prompts, validation, deterministic quality checks (polarity
flip, round-trip similarity, inter-persona agreement) and Markdown rendering.
It has no dependency on a network client or on Talos' runtime; the Plurals
agents that execute these prompts live in ``pipeline.py``.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

ROLE_ORDER: Tuple[str, ...] = (
    "reframer_a",
    "reframer_b",
    "question_architect",
    "stance_coder",
    "big_picture_auditor",
)
ROLE_LABELS: Dict[str, str] = {
    "reframer_a": "Reframer A — Structural Reframing Specialist (Content & Policy)",
    "reframer_b": "Reframer B — Pragmatics & Nuance Specialist",
    "question_architect": "Reverse-Question Architect",
    "stance_coder": "Stance Coder [-1, 1]",
    "big_picture_auditor": "Big-Picture Auditor",
}
POLARITY_TOLERANCE = 0.25
DUPLICATE_QUESTION_THRESHOLD = 0.82
INTER_PERSONA_MATCH_THRESHOLD = 0.40
MAX_STANCE = 1.0
MIN_STANCE = -1.0
NA_TOKENS = frozenset({
    "", "na", "n/a", "none", "null", "not addressed", "not_addressed",
    "δεν απαντάται", "δεν αναφέρεται", "άγνωστο", "αναπάντητο",
})
CLAIM_CATEGORIES: Tuple[str, ...] = (
    "ideological_policy",
    "factual_institutional",
    "biographical_demographic",
)


class ReverseQuestionError(ValueError):
    """A stage response or experiment artifact is unusable."""


# ---------------------------------------------------------------------------
# Greek-aware text helpers
# ---------------------------------------------------------------------------

_THINK_BLOCK = re.compile(r"<think\b[^>]*>(.*?)</think\s*>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN = re.compile(r"<think\b[^>]*>", re.IGNORECASE)
_JSON_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_WH_QUESTION_RE = re.compile(
    r"^(?:πώς|πως|γιατί|τι|ποιος|ποια|ποιο|ποιοι|ποιες|πού|που|πότε|"
    r"how|why|what|who|whom|whose|which|when|where)\b", re.IGNORECASE)
_NEGATION_RE = re.compile(
    r"(?:\bδεν\b|\bδεν\s+|\bόχι\b|\bμη\b|\bμην\b|\bνα\s+μην\b|"
    r"\bnot\b|\bno\b|\bnever\b|\bwithout\b|n't\b)", re.IGNORECASE)


def strip_think(text: str) -> str:
    raw = str(text or "")
    clean = _THINK_BLOCK.sub("", raw)
    opener = _THINK_OPEN.search(clean)
    if opener is not None:
        clean = clean[:opener.start()]
    return clean.strip()


def strip_code_fences(text: str) -> str:
    text = str(text or "").strip()
    if text.startswith("```"):
        text = _JSON_FENCE.sub("", text).strip()
    return text


def collapse(text: Any) -> str:
    return " ".join(str(text or "").split())


def normalize_greek(text: str) -> str:
    """NFD -> strip combining marks -> casefold (Greek final sigma safe)."""

    decomposed = unicodedata.normalize("NFD", str(text or ""))
    without_marks = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return without_marks.casefold()


def word_tokens(text: str) -> List[str]:
    return _WORD_RE.findall(normalize_greek(text))


_GREEK_LETTER_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")
_ANY_LETTER_RE = re.compile(r"[A-Za-z\u0370-\u03FF\u1F00-\u1FFF\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF\u0600-\u06FF]")
_FOREIGN_DISALLOWED_RE = re.compile(
    r"[\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF"
    r"\u0600-\u06FF\u0530-\u058F\u0590-\u05FF]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’.-]*")
_MIXED_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
LATIN_ALLOWLIST = frozenset({
    "ethos", "logos", "pathos", "trust", "funds", "fund", "cvc",
    "metropolitan", "phd", "postdoc", "ai", "gdp", "eu", "european",
    "talos", "plurals", "na",
})


_CYRILLIC_HOMOGLYPHS = str.maketrans({
    "А": "Α", "В": "Β", "Е": "Ε", "К": "Κ", "М": "Μ", "Н": "Η",
    "О": "Ο", "Р": "Ρ", "С": "Σ", "Т": "Τ", "Х": "Χ", "Υ": "Υ",
    "а": "α", "в": "β", "г": "γ", "д": "δ", "е": "ε", "з": "ζ",
    "и": "ι", "й": "ι", "к": "κ", "л": "λ", "м": "μ", "н": "η",
    "о": "ο", "п": "π", "р": "ρ", "с": "σ", "т": "τ", "у": "υ",
    "ф": "φ", "х": "χ", "і": "ι", "ј": "ι", "ѕ": "ς",
})
_GREEK_LATIN_REPLACEMENTS = {
    "privates": "ιδιωτικού", "private": "ιδιωτικός",
    "public": "δημόσιο", "university": "πανεπιστήμιο",
    "universities": "πανεπιστήμια", "college": "κολέγιο",
    "colleges": "κολέγια", "students": "φοιτητές",
    "teachers": "δάσκαλους", "funding": "χρηματοδότηση",
    "education": "εκπαίδευση", "health": "υγεία", "energy": "ενέργεια",
    "reform": "μεταρρύθμιση", "policy": "πολιτική",
    "government": "κυβέρνηση", "state": "κράτος", "law": "νόμος",
    "market": "αγορά", "construct": "κατασκευή", "ethos": "ήθος",
}
_GREEK_CLASS = "\u0370-\u03FF\u1F00-\u1FFF"
_MIXED_TOKEN_RE = re.compile(
    rf"(?:[{_GREEK_CLASS}]+[A-Za-z]+[A-Za-z{_GREEK_CLASS}]*"
    rf"|[A-Za-z]+[{_GREEK_CLASS}]+[A-Za-z{_GREEK_CLASS}]*)")


def _replace_mixed_token(match: re.Match[str]) -> str:
    token = match.group(0)
    pieces = re.findall(rf"[{_GREEK_CLASS}]+|[A-Za-z]+", token)
    replaced: List[str] = []
    for piece in pieces:
        if re.fullmatch(rf"[{_GREEK_CLASS}]+", piece):
            replaced.append(piece)
            continue
        repl = _GREEK_LATIN_REPLACEMENTS.get(piece.casefold())
        if repl is None:
            return token
        replaced.append(repl)
    return " ".join(part for part in replaced if part)


_GREEK_GLITCH_PHRASES = (
    ("according to the speaker", ""),
    ("according to speaker", ""),
    ("according to", ""),
    ("according", ""),
    ("private universities", "ιδιωτικά πανεπιστήμια"),
    ("private university", "ιδιωτικό πανεπιστήμιο"),
    ("universities", "πανεπιστήμια"),
    ("university", "πανεπιστήμιο"),
    ("private", "ιδιωτικό"),
    ("可能存在", "μπορεί να υπάρχουν"),
    ("qualité", "ποιότητα"),
    ("qualit", "ποιότητα"),
    ("politikής", "πολιτικής"),
    ("politik", "πολιτική"),
    ("coexistence", "συνύπαρξης"),
    ("albeit", "αν και"),
    ("政策", "πολιτικές"),
    ("plutôtthan", "μάλλον παρά"),
    ("plutôt", "μάλλον"),
    ("porisma", "πόρισμα"),
    ("ц", "τσ"),
    ("я", "ια"),
)


def clean_greek_text(text: str) -> str:
    """Repair deterministic homoglyph and Greek/Latin token bleeds."""

    value = str(text or "").translate(_CYRILLIC_HOMOGLYPHS)
    for source, target in _GREEK_GLITCH_PHRASES:
        value = value.replace(source, target)
    value = _MIXED_TOKEN_RE.sub(_replace_mixed_token, value)
    return collapse(value)


def _clean_strings(value: Any) -> Any:
    if isinstance(value, str):
        return clean_greek_text(value)
    if isinstance(value, list):
        return [_clean_strings(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _clean_strings(item) for key, item in value.items()}
    return value


def greek_letter_ratio(text: str) -> float:
    letters = _ANY_LETTER_RE.findall(str(text or ""))
    if not letters:
        return 0.0
    return len(_GREEK_LETTER_RE.findall(str(text or ""))) / len(letters)


def language_fidelity_issues(
    text: str,
    answer: str,
    *,
    require_greek: bool = True,
    allow_latin: Iterable[str] = (),
) -> List[str]:
    """Detect foreign-script glitches or accidental English in Greek output."""

    value = str(text or "")
    if not value.strip():
        return []
    issues: List[str] = []
    if _FOREIGN_DISALLOWED_RE.search(value):
        issues.append("foreign-script characters in Greek text")
    source_latin = {
        word.casefold().strip("'’.-")
        for word in _LATIN_WORD_RE.findall(str(answer or ""))
    }
    allowed = set(LATIN_ALLOWLIST) | {
        str(word).casefold() for word in allow_latin} | source_latin
    for word in _MIXED_WORD_RE.findall(value):
        if _GREEK_LETTER_RE.search(word) and any(
                ch.isascii() and ch.isalpha() for ch in word):
            issues.append(f"mixed Greek/Latin token {word!r}")
    for match in _LATIN_WORD_RE.finditer(value):
        word = match.group(0)
        key = word.casefold().strip("'’.-")
        if key in allowed:
            continue
        if word.isupper() and len(word) <= 8:
            continue
        issues.append(f"unexpected Latin word {word!r}")
    greek_letters = _GREEK_LETTER_RE.findall(value)
    if require_greek and greek_letters:
        if greek_letter_ratio(value) < 0.5:
            issues.append(
                f"text is not predominantly Greek (ratio "
                f"{greek_letter_ratio(value):.2f})")
    return issues


def _content_tokens(text: str) -> List[str]:
    return [token for token in word_tokens(text) if len(token) > 1]


def _ngrams(tokens: Sequence[str], n: int) -> set[Tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def cosine_tokens(left: str, right: str) -> float:
    a = Counter(_content_tokens(left))
    b = Counter(_content_tokens(right))
    if not a or not b:
        return 1.0 if not a and not b else 0.0
    dot = sum(a[key] * b.get(key, 0) for key in a)
    norm_a = math.sqrt(sum(value * value for value in a.values()))
    norm_b = math.sqrt(sum(value * value for value in b.values()))
    if not norm_a or not norm_b:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def jaccard_sets(left: Iterable[Any], right: Iterable[Any]) -> float:
    a, b = set(left), set(right)
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def question_similarity(left: str, right: str) -> float:
    """Semantic similarity tuned for short Greek Yes/No questions."""

    left_text = collapse(left)
    right_text = collapse(right)
    if not left_text and not right_text:
        return 1.0
    if not left_text or not right_text:
        return 0.0
    if normalize_greek(left_text) == normalize_greek(right_text):
        return 1.0
    left_tokens = _content_tokens(left_text)
    right_tokens = _content_tokens(right_text)
    if not left_tokens or not right_tokens:
        return 0.0
    left_stems = set(_stem_tokens(left_tokens))
    right_stems = set(_stem_tokens(right_tokens))
    intersection = len(left_stems & right_stems)
    containment = intersection / min(len(left_stems), len(right_stems))
    jaccard = intersection / len(left_stems | right_stems)
    cosine = cosine_tokens(
        " ".join(_stem_tokens(left_tokens)),
        " ".join(_stem_tokens(right_tokens)))
    char = jaccard_sets(_char_ngrams(left_text), _char_ngrams(right_text))
    return max(0.0, min(
        1.0, 0.4 * containment + 0.3 * cosine + 0.2 * jaccard + 0.1 * char))


def _stem_tokens(tokens: Sequence[str]) -> List[str]:
    # Light stem for Greek inflection: keep a short prefix for longer words.
    return [token[:4] if len(token) > 4 else token for token in tokens]


def _char_ngrams(text: str, n: int = 4) -> set[str]:
    normalized = " ".join(
        _WORD_RE.findall(normalize_greek(collapse(text))))
    if len(normalized) < n:
        return {normalized} if normalized else set()
    return {normalized[i:i + n] for i in range(len(normalized) - n + 1)}


def semantic_similarity(left: str, right: str) -> float:
    """Deterministic Greek-aware lexical-semantic similarity in [0, 1].

    Combines light-stem token cosine (Greek inflection tolerant), exact
    content-word cosine and character 4-gram Jaccard.  It is purely local
    (no embedding service/network) so round-trip checks are reproducible
    across dry and live runs; identical strings yield 1.0.
    """

    left_text = collapse(left)
    right_text = collapse(right)
    if not left_text and not right_text:
        return 1.0
    if not left_text or not right_text:
        return 0.0
    if normalize_greek(left_text) == normalize_greek(right_text):
        return 1.0
    left_tokens = _content_tokens(left_text)
    right_tokens = _content_tokens(right_text)
    word_cos = cosine_tokens(left_text, right_text)
    stem_cos = cosine_tokens(
        " ".join(_stem_tokens(left_tokens)),
        " ".join(_stem_tokens(right_tokens)))
    char_jac = jaccard_sets(_char_ngrams(left_text), _char_ngrams(right_text))
    return max(0.0, min(1.0, 0.5 * stem_cos + 0.25 * word_cos + 0.25 * char_jac))


# ---------------------------------------------------------------------------
# Output schemas
# ---------------------------------------------------------------------------

class ReframerAPosition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str
    evidence_quote: str = ""
    policy_domain: str = ""

    @field_validator("claim", "evidence_quote", "policy_domain")
    @classmethod
    def _text(cls, value: str) -> str:
        return collapse(value)


class ReframerAOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    main_themes: List[str] = Field(min_length=1)
    explicit_positions: List[ReframerAPosition] = Field(min_length=1)
    policy_instruments: List[str] = Field(default_factory=list)
    factual_claims: List[str] = Field(default_factory=list)

    @field_validator("main_themes", "policy_instruments", "factual_claims")
    @classmethod
    def _clean_list(cls, value: List[str]) -> List[str]:
        return [collapse(item) for item in value if collapse(item)]


class NuanceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str
    evidence_quote: str = ""

    @field_validator("description", "evidence_quote")
    @classmethod
    def _text(cls, value: str) -> str:
        return collapse(value)


class ReframerBOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concessions: List[NuanceItem] = Field(default_factory=list)
    conditions: List[NuanceItem] = Field(default_factory=list)
    contradictions_or_tensions: List[NuanceItem] = Field(default_factory=list)
    rhetorical_framing: List[NuanceItem] = Field(default_factory=list)
    cross_thematic_links: List[NuanceItem] = Field(default_factory=list)
    implicit_stances: List[NuanceItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def _nonempty(self) -> "ReframerBOutput":
        total = sum(len(getattr(self, name)) for name in (
            "concessions", "conditions", "contradictions_or_tensions",
            "rhetorical_framing", "cross_thematic_links", "implicit_stances"))
        if total == 0:
            raise ValueError(
                "Reframer B must report at least one nuance/concession/"
                "condition/framing/cross-thematic item")
        return self

    def all_items(self) -> List[NuanceItem]:
        items: List[NuanceItem] = []
        for name in ("concessions", "conditions",
                     "contradictions_or_tensions", "rhetorical_framing",
                     "cross_thematic_links", "implicit_stances"):
            items.extend(getattr(self, name))
        return items


class SubAxis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    reverse_question: str
    rationale: str = ""
    question_type: str = "policy"
    specific_details: List[str] = Field(default_factory=list)

    @field_validator("id", "reverse_question", "rationale", "question_type")
    @classmethod
    def _collapse_fields(cls, value: str) -> str:
        return collapse(value)

    @field_validator("specific_details", mode="before")
    @classmethod
    def _details(cls, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, (list, tuple)):
            value = [value]
        cleaned: List[str] = []
        for entry in value:
            if entry is None:
                continue
            if isinstance(entry, Mapping):
                text = "; ".join(
                    collapse(str(item)) for item in entry.values()
                    if collapse(str(item)))
            else:
                text = collapse(str(entry))
            if text:
                cleaned.append(text)
        return cleaned

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,31}", value):
            raise ValueError("id must be a short ASCII identifier")
        return value

    @field_validator("reverse_question")
    @classmethod
    def _question(cls, value: str) -> str:
        if not value:
            raise ValueError("reverse_question must not be blank")
        if not value.endswith(("?", ";")):
            raise ValueError(
                "reverse_question must be a closed question ending with ? or ;")
        if len(value.split()) > 40:
            raise ValueError("reverse_question must stay concise (<=40 words)")
        return value


class RhetoricalItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: str = "ethos"
    description: str
    evidence_quote: str = ""

    @field_validator("category", mode="before")
    @classmethod
    def _category(cls, value: Any) -> str:
        raw = collapse(str(value or "ethos"))
        key = raw.casefold().replace("-", "_").replace(" ", "_")
        aliases = {
            "emotion": "emotion",
            "emotional": "emotion",
            "affect": "emotion",
            "identity": "identity_shift",
            "dual_identity": "identity_shift",
            "identity_shift": "identity_shift",
            "persona": "identity_shift",
            "persona_shift": "identity_shift",
            "rhetoric": "ethos",
            "rhetorical_framing": "ethos",
            "framing": "ethos",
            "ethos": "ethos",
            "insult": "insult",
            "insulting": "insult",
            "evaluation": "insult",
            "emotive_evaluation": "insult",
        }
        return aliases.get(key, "ethos")

    @field_validator("description", "evidence_quote")
    @classmethod
    def _clean(cls, value: str) -> str:
        return collapse(value)

    @model_validator(mode="after")
    def _nonempty(self) -> "RhetoricalItem":
        if not self.description:
            raise ValueError("rhetorical item description must not be blank")
        return self


class ArchitectureOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sub_axes: List[SubAxis] = Field(min_length=1)
    deduplication_notes: str = ""
    excluded_rhetorical_items: List[RhetoricalItem] = Field(
        default_factory=list)

    @model_validator(mode="after")
    def _unique_axes(self) -> "ArchitectureOutput":
        ids = [axis.id for axis in self.sub_axes]
        if len(ids) != len(set(ids)):
            raise ValueError("sub-axis ids must be unique")
        duplicates = find_duplicate_question_pairs(
            [axis.reverse_question for axis in self.sub_axes],
            threshold=DUPLICATE_QUESTION_THRESHOLD)
        if duplicates:
            raise ValueError(
                "sub-axes contain near-duplicate questions that must be "
                f"merged/split first: {duplicates}")
        return self


class StanceCoding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    reverse_question: str
    stance: Optional[float] = None
    evidence: str = ""
    negated_question: str = ""
    negated_stance: Optional[float] = None
    confidence: Optional[float] = None
    rationale: str = ""
    ideological_salience: Optional[float]
    claim_category: str
    salience_rationale: str

    @field_validator("stance", "negated_stance", mode="before")
    @classmethod
    def _stance(cls, value: Any) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, str):
            text = collapse(value).casefold()
            if text in NA_TOKENS:
                return None
            value = text.replace(",", ".")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"stance must be numeric [-1,1] or NA, got {value!r}")
        if not math.isfinite(number) or number < MIN_STANCE or number > MAX_STANCE:
            raise ValueError(f"stance must lie in [-1, 1], got {number}")
        return round(number, 4)

    @field_validator("confidence", mode="before")
    @classmethod
    def _confidence(cls, value: Any) -> Optional[float]:
        if value is None or (isinstance(value, str) and value.strip().casefold() in NA_TOKENS):
            return None
        number = float(value)
        if not 0.0 <= number <= 1.0:
            raise ValueError("confidence must lie in [0, 1]")
        return round(number, 4)

    @field_validator("ideological_salience", mode="before")
    @classmethod
    def _ideological_salience(cls, value: Any) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, str):
            text = collapse(value).casefold()
            if text in NA_TOKENS:
                return None
            value = text.replace(",", ".")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                "ideological_salience must be numeric in [0, 1] or null, "
                f"got {value!r}")
        if not math.isfinite(number) or number < 0.0 or number > 1.0:
            raise ValueError(
                f"ideological_salience must lie in [0, 1], got {number}")
        return round(number, 4)

    @field_validator("claim_category")
    @classmethod
    def _claim_category(cls, value: str) -> str:
        text = collapse(value)
        if text not in CLAIM_CATEGORIES:
            raise ValueError(
                "claim_category must be one of "
                + ", ".join(CLAIM_CATEGORIES)
                + f"; got {value!r}")
        return text

    @field_validator("salience_rationale")
    @classmethod
    def _salience_rationale(cls, value: str) -> str:
        text = collapse(value)
        if not text:
            raise ValueError("salience_rationale must not be blank")
        return text

    @field_validator("id", "reverse_question", "evidence", "negated_question",
                     "rationale")
    @classmethod
    def _clean(cls, value: str) -> str:
        return collapse(value)

    @model_validator(mode="after")
    def _iconic(self) -> "StanceCoding":
        if self.stance is None:
            if self.evidence:
                # NA coding need not cite a supporting excerpt.
                pass
        else:
            if not self.evidence:
                raise ValueError(
                    f"coding {self.id}: numeric stance requires a verbatim "
                    "evidence quote")
            if self.ideological_salience is None:
                raise ValueError(
                    f"coding {self.id}: numeric stance requires "
                    "ideological_salience in [0, 1]")
        return self


class StanceCodingOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    codings: List[StanceCoding] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> "StanceCodingOutput":
        ids = [item.id for item in self.codings]
        if len(ids) != len(set(ids)):
            raise ValueError("coding ids must be unique")
        return self


class ReconstructionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reconstruction: str = Field(min_length=1)

    @field_validator("reconstruction")
    @classmethod
    def _clean(cls, value: str) -> str:
        return collapse(value)


class AuditOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    missed_points: List[str] = Field(default_factory=list)
    duplicates_remaining: List[str] = Field(default_factory=list)
    stance_evidence_mismatches: List[str] = Field(default_factory=list)
    salience_misclassifications: List[str] = Field(default_factory=list)
    ethos_separated_from_policy: bool = True
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    round_trip_faithfulness_score: float = Field(ge=0.0, le=1.0)
    summary: str = ""

    @field_validator("faithfulness_score", "round_trip_faithfulness_score")
    @classmethod
    def _round(cls, value: float) -> float:
        return round(float(value), 4)

    @field_validator("missed_points", "duplicates_remaining",
                     "stance_evidence_mismatches",
                     "salience_misclassifications")
    @classmethod
    def _clean_list(cls, value: List[str]) -> List[str]:
        return [collapse(item) for item in value if collapse(item)]

    @field_validator("summary")
    @classmethod
    def _clean_summary(cls, value: str) -> str:
        return collapse(value)


@dataclass(frozen=True)
class FinalRow:
    index: int
    id: str
    question: str
    stance: Optional[float]
    evidence: str
    specific_details: Tuple[str, ...] = ()
    ideological_salience: Optional[float] = None
    claim_category: str = ""
    salience_rationale: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "id": self.id,
            "reverse_question": self.question,
            "stance": self.stance,
            "evidence": self.evidence,
            "specific_details": list(self.specific_details),
            "ideological_salience": self.ideological_salience,
            "claim_category": self.claim_category,
            "salience_rationale": self.salience_rationale,
        }


# ---------------------------------------------------------------------------
# Parsing / normalization
# ---------------------------------------------------------------------------

def parse_json_payload(text: str) -> Any:
    clean = strip_code_fences(strip_think(text))
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    if clean.lstrip().startswith("["):
        items: List[Any] = []
        position = 0
        while True:
            index = clean.find("{", position)
            if index < 0:
                break
            try:
                candidate, end = decoder.raw_decode(clean[index:])
            except json.JSONDecodeError:
                position = index + 1
                continue
            if isinstance(candidate, dict):
                items.append(candidate)
            position = index + end
        if items:
            return items
    # Prefer a parseable top-level object over arbitrary inner lists (e.g.
    # an empty "specific_details": [] must not be mistaken for the payload).
    for index, char in enumerate(clean):
        if char != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(clean[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            return candidate
    for index, char in enumerate(clean):
        if char != "[":
            continue
        try:
            candidate, _ = decoder.raw_decode(clean[index:])
        except json.JSONDecodeError:
            continue
        if (isinstance(candidate, list) and candidate
                and all(isinstance(item, Mapping) for item in candidate)):
            return candidate
    raise ReverseQuestionError("response did not contain a parseable JSON payload")


def _unwrap(payload: Any, keys: Sequence[str]) -> Any:
    if isinstance(payload, list) and len(payload) == 1 and isinstance(payload[0], Mapping):
        payload = payload[0]
    if isinstance(payload, Mapping):
        for key in keys:
            if key in payload and isinstance(payload[key], Mapping):
                return payload[key]
    return payload


def _underscore_keys(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key).strip().replace("-", "_").replace(" ", "_"): _underscore_keys(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_underscore_keys(item) for item in value]
    return value


def normalize_reframer_a_payload(payload: Any) -> Mapping[str, Any]:
    payload = _underscore_keys(
        _unwrap(payload, ("reframer_a", "structural_reframing", "output")))
    if not isinstance(payload, Mapping):
        raise ReverseQuestionError("Reframer A output must be a JSON object")
    return payload


def normalize_reframer_b_payload(payload: Any) -> Mapping[str, Any]:
    payload = _underscore_keys(
        _unwrap(payload, ("reframer_b", "pragmatics_nuance", "output")))
    if not isinstance(payload, Mapping):
        raise ReverseQuestionError("Reframer B output must be a JSON object")
    return payload


def _normalize_rhetorical_items(value: Any) -> Any:
    if value is None:
        return []
    if isinstance(value, (str, Mapping)):
        value = [value]
    if not isinstance(value, list):
        return value
    items: List[Any] = []
    for entry in value:
        if isinstance(entry, str):
            items.append({
                "category": "ethos",
                "description": entry,
                "evidence_quote": "",
            })
        elif isinstance(entry, Mapping):
            item = dict(entry)
            alias_groups = {
                "description": ("item", "text", "label"),
                "category": ("type", "kind"),
                "evidence_quote": ("evidence", "quote", "excerpt"),
            }
            for target, aliases in alias_groups.items():
                if target not in item:
                    for alias in aliases:
                        if alias in item:
                            item[target] = item[alias]
                            break
                for alias in aliases:
                    item.pop(alias, None)
            quote = item.get("evidence_quote")
            if isinstance(quote, str):
                item["evidence_quote"] = _strip_evidence_wrappers(quote)
            items.append(item)
        else:
            items.append(entry)
    return items


def _normalize_sub_axes(value: Any) -> Any:
    if not isinstance(value, list):
        return value
    axes: List[Any] = []
    for entry in value:
        if isinstance(entry, Mapping):
            item = dict(entry)
            if "specific_details" not in item:
                for alias in ("specifics", "details", "specific_figures",
                              "stripped_details"):
                    if alias in item:
                        item["specific_details"] = item[alias]
                        break
            for alias in ("specifics", "details", "specific_figures",
                          "stripped_details"):
                item.pop(alias, None)
            axes.append(item)
        else:
            axes.append(entry)
    return axes


def normalize_architecture_payload(payload: Any) -> Mapping[str, Any]:
    if isinstance(payload, list):
        return {"sub_axes": _normalize_sub_axes(_underscore_keys(payload)),
                "excluded_rhetorical_items": []}
    payload = _underscore_keys(
        _unwrap(payload, ("architecture", "reverse_question_table", "output")))
    if isinstance(payload, Mapping):
        data = dict(payload)
        if "sub_axes" not in data:
            for alias in ("axes", "questions", "subaxes"):
                if isinstance(data.get(alias), list):
                    data["sub_axes"] = data[alias]
                    break
        for alias in ("axes", "questions", "subaxes"):
            data.pop(alias, None)
        data["sub_axes"] = _normalize_sub_axes(data.get("sub_axes"))
        if "excluded_rhetorical_items" not in data:
            for alias in ("excluded_rhetoric", "rhetorical_items",
                          "excluded_items"):
                if alias in data:
                    data["excluded_rhetorical_items"] = data[alias]
                    break
        for alias in ("excluded_rhetoric", "rhetorical_items",
                      "excluded_items"):
            data.pop(alias, None)
        data["excluded_rhetorical_items"] = _normalize_rhetorical_items(
            data.get("excluded_rhetorical_items"))
        return data
    raise ReverseQuestionError("Architect output must be a JSON object")


def normalize_coding_payload(payload: Any, architecture: ArchitectureOutput) -> Mapping[str, Any]:
    if isinstance(payload, list):
        payload = {"codings": payload}
    payload = _underscore_keys(
        _unwrap(payload, ("coding", "stance_coding", "output")))
    if not isinstance(payload, Mapping):
        raise ReverseQuestionError("Stance coder output must be a JSON object")
    data = dict(payload)
    rows = data.get("codings")
    if rows is None:
        for alias in ("items", "rows", "stances"):
            if isinstance(data.get(alias), list):
                rows = data[alias]
                break
    if not isinstance(rows, list):
        raise ReverseQuestionError("Stance coder output must contain codings[]")
    by_id = {axis.id: axis for axis in architecture.sub_axes}
    cleaned_rows: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            cleaned_rows.append(row)
            continue
        item = dict(row)
        if "id" not in item:
            for alias in ("sub_axis_id", "axis_id"):
                if alias in item:
                    item["id"] = item[alias]
                    break
        if "reverse_question" not in item and item.get("id") in by_id:
            item["reverse_question"] = by_id[str(item["id"])].reverse_question
        if "stance" not in item:
            for alias in ("score", "value"):
                if alias in item:
                    item["stance"] = item[alias]
                    break
        if "negated_stance" not in item:
            for alias in ("negated_score", "polarity_flip_score",
                          "opposite_stance"):
                if alias in item:
                    item["negated_stance"] = item[alias]
                    break
        if "evidence" not in item:
            for alias in ("evidence_quote", "quote", "excerpt"):
                if alias in item:
                    item["evidence"] = item[alias]
                    break
        if "negated_question" not in item:
            for alias in ("negated", "opposite_question"):
                if alias in item:
                    item["negated_question"] = item[alias]
                    break
        if "ideological_salience" not in item:
            for alias in ("salience", "salience_score",
                          "ideological_salience_score"):
                if alias in item:
                    item["ideological_salience"] = item.pop(alias)
                    break
        if "claim_category" not in item:
            for alias in ("category", "claim_type", "sub_axis_category"):
                if alias in item:
                    item["claim_category"] = item.pop(alias)
                    break
        if "salience_rationale" not in item:
            for alias in ("salience_reason", "salience_justification",
                          "salience_explanation"):
                if alias in item:
                    item["salience_rationale"] = item.pop(alias)
                    break
        if "evidence" in item:
            item["evidence"] = _strip_evidence_wrappers(item.get("evidence") or "")
        reverse_question = collapse(item.get("reverse_question") or "")
        negated_question = collapse(item.get("negated_question") or "")
        if (not negated_question or normalize_greek(negated_question)
                == normalize_greek(reverse_question)):
            item["negated_question"] = negate_greek_question(reverse_question)
        cleaned_rows.append(item)
    data["codings"] = cleaned_rows
    return data


def normalize_audit_payload(payload: Any) -> Mapping[str, Any]:
    payload = _underscore_keys(
        _unwrap(payload, ("audit", "audit_report", "output")))
    if not isinstance(payload, Mapping):
        raise ReverseQuestionError("Auditor output must be a JSON object")
    data = dict(payload)
    aliases = {
        "missed_points": ("missed", "omissions"),
        "duplicates_remaining": ("duplicates",),
        "stance_evidence_mismatches": (
            "stance_mismatches", "stance_evidence_issues", "mismatches"),
        "salience_misclassifications": (
            "salience_misclassification", "salience_issues",
            "salience_errors"),
        "ethos_separated_from_policy": ("ethos_separation",),
        "faithfulness_score": ("faithfulness",),
        "round_trip_faithfulness_score": ("round_trip_score", "round_trip"),
    }
    for target, names in aliases.items():
        if target not in data:
            for name in names:
                if name in data:
                    data[target] = data[name]
                    break
        for name in names:
            data.pop(name, None)
    return data


_GREEK_LEADING_ARTICLES = frozenset({
    "το", "η", "ο", "τα", "οι", "τον", "την", "του", "της", "τους",
    "τις", "σε", "με", "για", "αν", "όταν", "ως", "κατά", "μεταξύ",
})


def negate_greek_question(question: str) -> str:
    """Deterministically build a clean Greek logical negation of a question."""

    text = collapse(question).rstrip("?;").strip()
    if not text:
        return ""
    first = text.split()[0]
    lowered_first = normalize_greek(first)
    if lowered_first == "δεν":
        return text + ";"
    if lowered_first in _GREEK_LEADING_ARTICLES:
        body = text[0].lower() + text[1:]
        return f"Δεν ισχύει ότι {body};"
    body = text[0].lower() + text[1:]
    return f"Δεν {body};"


def _strip_evidence_wrappers(evidence: str) -> str:
    text = collapse(evidence)
    pairs = (("«", "»"), ('"', '"'), ("“", "”"), ("'", "'"), ("`", "`"))
    for left, right in pairs:
        if len(text) >= 2 and text.startswith(left) and text.endswith(right):
            text = text[len(left):-len(right)].strip()
            break
    text = re.sub(r"^(?:\.\.\.|…)\s*|\s*(?:\.\.\.|…)$", "", text).strip()
    return text


def validate_evidence_verbatim(answer: str, evidence: str) -> bool:
    if not collapse(evidence):
        return False
    return collapse(evidence) in collapse(answer)


def validate_coding_payload(payload: Mapping[str, Any], *,
                            architecture: ArchitectureOutput,
                            answer: str) -> StanceCodingOutput:
    coding = StanceCodingOutput.model_validate(
        _clean_strings(normalize_coding_payload(payload, architecture)))
    expected_ids = [axis.id for axis in architecture.sub_axes]
    actual_ids = [item.id for item in coding.codings]
    missing = [item for item in expected_ids if item not in actual_ids]
    extra = [item for item in actual_ids if item not in expected_ids]
    if missing or extra:
        raise ReverseQuestionError(
            f"stance coding must cover exactly the architecture ids "
            f"(missing={missing}, extra={extra})")
    for row in coding.codings:
        if row.stance is not None and not validate_evidence_verbatim(answer, row.evidence):
            raise ReverseQuestionError(
                f"coding {row.id}: evidence must be a verbatim substring of "
                "the original answer")
        if row.stance is None and row.negated_stance is not None:
            # An NA proposition cannot have an opposite numeric stance.
            raise ReverseQuestionError(
                f"coding {row.id}: NA stance requires negated_stance NA as well")
        if row.stance is not None and row.negated_stance is None:
            raise ReverseQuestionError(
                f"coding {row.id}: numeric stance requires a numeric negated_stance")
    return coding


def validate_architecture(payload: Mapping[str, Any]) -> ArchitectureOutput:
    return ArchitectureOutput.model_validate(
        _clean_strings(normalize_architecture_payload(payload)))


def validate_reframer_a(payload: Mapping[str, Any]) -> ReframerAOutput:
    return ReframerAOutput.model_validate(
        _clean_strings(normalize_reframer_a_payload(payload)))


def validate_reframer_b(payload: Mapping[str, Any]) -> ReframerBOutput:
    return ReframerBOutput.model_validate(
        _clean_strings(normalize_reframer_b_payload(payload)))


def validate_audit(payload: Mapping[str, Any]) -> AuditOutput:
    return AuditOutput.model_validate(
        _clean_strings(_underscore_keys(normalize_audit_payload(payload))))


def validation_message(exc: BaseException) -> str:
    if isinstance(exc, ValidationError):
        parts = []
        for error in exc.errors()[:8]:
            loc = ".".join(str(item) for item in error.get("loc", ()))
            parts.append(f"{loc}: {error.get('msg')}")
        return "; ".join(parts)
    return str(exc)


# ---------------------------------------------------------------------------
# Deterministic quality checks
# ---------------------------------------------------------------------------

def find_duplicate_question_pairs(
    questions: Sequence[str],
    *,
    threshold: float = DUPLICATE_QUESTION_THRESHOLD,
) -> List[Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    for i in range(len(questions)):
        for j in range(i + 1, len(questions)):
            score = question_similarity(questions[i], questions[j])
            if score >= threshold:
                pairs.append({
                    "i": i, "j": j, "similarity": round(score, 4),
                    "question_i": questions[i], "question_j": questions[j],
                })
    return pairs


def atomicity_report(questions: Sequence[str]) -> Dict[str, Any]:
    """Heuristic atomicity/closed-question audit for the final table."""

    rows: List[Dict[str, Any]] = []
    compound_markers = re.compile(
        r"(?:\bκαι\b|\bή\b|\band\b|\bor\b)", re.IGNORECASE)
    for index, question in enumerate(questions, start=1):
        text = collapse(question)
        connectors = len(compound_markers.findall(text))
        words = word_tokens(text)
        closed = text.endswith(("?", ";"))
        wh = bool(_WH_QUESTION_RE.match(normalize_greek(text.split()[0]) if text.split() else ""))
        compound_risk = bool(connectors >= 2 or len(words) > 32)
        rows.append({
            "index": index,
            "reverse_question": text,
            "closed_ended": closed,
            "wh_question_risk": wh,
            "word_count": len(words),
            "connector_count": connectors,
            "compound_risk": compound_risk,
        })
    return {
        "count": len(rows),
        "closed_ended_all": all(item["closed_ended"] for item in rows),
        "compound_risk_ids": [
            item["index"] for item in rows if item["compound_risk"]],
        "items": rows,
    }


def polarity_flip_check(
    rows: Sequence[StanceCoding | FinalRow],
    *,
    tolerance: float = POLARITY_TOLERANCE,
) -> Dict[str, Any]:
    evaluated = 0
    passed = 0
    skipped_na = 0
    violations: List[Dict[str, Any]] = []
    for row in rows:
        stance = getattr(row, "stance", None)
        negated = getattr(row, "negated_stance", None)
        negated_question = getattr(row, "negated_question", "")
        row_id = getattr(row, "id", "")
        if stance is None:
            skipped_na += 1
            continue
        evaluated += 1
        if negated is None:
            violations.append({
                "id": row_id,
                "stance": stance,
                "negated_stance": None,
                "sum": None,
                "reason": "missing negated stance",
            })
            continue
        total = round(float(stance) + float(negated), 4)
        negation_cue = bool(_NEGATION_RE.search(negated_question or ""))
        if abs(total) <= tolerance:
            passed += 1
        else:
            violations.append({
                "id": row_id,
                "stance": stance,
                "negated_stance": negated,
                "sum": total,
                "negation_cue": negation_cue,
                "reason": "polarity sum exceeds tolerance",
            })
    return {
        "tolerance": tolerance,
        "evaluated": evaluated,
        "passed": passed,
        "pass_rate": round(passed / evaluated, 4) if evaluated else 1.0,
        "skipped_na": skipped_na,
        "violations": violations,
        "passed_all": not violations,
    }


def round_trip_check(
    original: str,
    reconstruction: str,
    *,
    auditor_score: Optional[float] = None,
) -> Dict[str, Any]:
    similarity = semantic_similarity(original, reconstruction)
    return {
        "similarity": round(similarity, 4),
        "method": "greek_stem_word_char_ngram_similarity",
        "reconstruction_chars": len(collapse(reconstruction)),
        "auditor_round_trip_score": auditor_score,
    }


def _quote_preserved(quote: str, table_text: str,
                     table_pieces: Sequence[str] = ()) -> bool:
    if not collapse(quote):
        return True
    if collapse(quote) in table_text:
        return True
    quote_tokens = _content_tokens(quote)
    if quote_tokens:
        table_tokens = set(_content_tokens(table_text))
        overlap = len(set(quote_tokens) & table_tokens) / len(set(quote_tokens))
        if overlap >= 0.75:
            return True
    for piece in table_pieces:
        if semantic_similarity(quote, piece) >= 0.42:
            return True
    return False


def nuance_coverage_report(
    answer: str,
    reframer_a: ReframerAOutput,
    reframer_b: ReframerBOutput,
    rows: Sequence[FinalRow],
) -> Dict[str, Any]:
    table_pieces = [f"{row.question} {row.evidence}" for row in rows]
    table_text = " ".join(table_pieces)
    items: List[Dict[str, Any]] = []
    for position in reframer_a.explicit_positions:
        quoted = position.evidence_quote or position.claim
        items.append({
            "source": "reframer_a",
            "kind": "explicit_position",
            "description": position.claim,
            "quote": position.evidence_quote,
            "preserved": _quote_preserved(quoted, table_text, table_pieces),
        })
    for item in reframer_a.factual_claims:
        items.append({
            "source": "reframer_a", "kind": "factual_claim",
            "description": item, "quote": item,
            "preserved": _quote_preserved(item, table_text, table_pieces),
        })
    for category in ("concessions", "conditions",
                     "contradictions_or_tensions", "cross_thematic_links",
                     "implicit_stances"):
        for item in getattr(reframer_b, category):
            items.append({
                "source": "reframer_b", "kind": category,
                "description": item.description, "quote": item.evidence_quote,
                "preserved": _quote_preserved(
                    item.evidence_quote or item.description, table_text,
                    table_pieces),
            })
    rhetorical = []
    for item in reframer_b.rhetorical_framing:
        probe = item.evidence_quote or item.description
        leaked = _quote_preserved(probe, table_text, table_pieces)
        rhetorical.append({
            "description": item.description,
            "quote": item.evidence_quote,
            "kept_out_of_policy_table": not leaked,
        })
    missing = [item for item in items if not item["preserved"]]
    return {
        "total_items": len(items),
        "preserved_items": len(items) - len(missing),
        "coverage": round((len(items) - len(missing)) / len(items), 4)
        if items else 1.0,
        "missing": missing,
        "items": items,
        "rhetorical_framing_items": rhetorical,
        "rhetorical_leaked_into_policy": sum(
            1 for item in rhetorical if not item["kept_out_of_policy_table"]),
    }


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    dx = [x - mean_x for x in xs]
    dy = [y - mean_y for y in ys]
    denom = math.sqrt(sum(x * x for x in dx) * sum(y * y for y in dy))
    if denom == 0:
        return None
    return round(max(-1.0, min(1.0, sum(a * b for a, b in zip(dx, dy)) / denom)), 4)


def inter_persona_agreement(
    rows_a: Sequence[FinalRow],
    rows_b: Sequence[FinalRow],
    *,
    match_threshold: float = INTER_PERSONA_MATCH_THRESHOLD,
    stance_tolerance: float = POLARITY_TOLERANCE,
) -> Dict[str, Any]:
    """Compare two independent tables: sub-axis overlap + stance agreement.

    Questions are matched one-to-one by deterministic Greek-aware semantic
    similarity (greedy highest-score pairing above ``match_threshold``).
    """

    candidates: List[Tuple[float, int, int]] = []
    for i, row_a in enumerate(rows_a):
        for j, row_b in enumerate(rows_b):
            score = question_similarity(row_a.question, row_b.question)
            if score >= match_threshold:
                candidates.append((score, i, j))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_a: set[int] = set()
    used_b: set[int] = set()
    matches: List[Dict[str, Any]] = []
    stance_diffs: List[float] = []
    xs: List[float] = []
    ys: List[float] = []
    within = 0
    same_sign = 0
    numeric_pairs = 0
    for score, i, j in candidates:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        row_a, row_b = rows_a[i], rows_b[j]
        match: Dict[str, Any] = {
            "row_a": row_a.id,
            "row_b": row_b.id,
            "question_a": row_a.question,
            "question_b": row_b.question,
            "question_similarity": round(score, 4),
            "stance_a": row_a.stance,
            "stance_b": row_b.stance,
        }
        if row_a.stance is not None and row_b.stance is not None:
            diff = abs(float(row_a.stance) - float(row_b.stance))
            match["stance_abs_diff"] = round(diff, 4)
            stance_diffs.append(diff)
            xs.append(float(row_a.stance))
            ys.append(float(row_b.stance))
            numeric_pairs += 1
            if diff <= stance_tolerance:
                within += 1
            if (row_a.stance > 0 and row_b.stance > 0) or (
                    row_a.stance < 0 and row_b.stance < 0):
                same_sign += 1
        matches.append(match)
    matched_count = len(matches)
    union = len(rows_a) + len(rows_b) - matched_count
    jaccard = (matched_count / union) if union else 1.0
    overlap_min = (matched_count / min(len(rows_a), len(rows_b))
                   if rows_a and rows_b else 0.0)
    mean_abs_diff = (sum(stance_diffs) / len(stance_diffs)
                     if stance_diffs else None)
    return {
        "count_a": len(rows_a),
        "count_b": len(rows_b),
        "matched_sub_axes": matched_count,
        "sub_axis_overlap": {
            "jaccard": round(jaccard, 4),
            "overlap_coefficient": round(overlap_min, 4),
            "match_threshold": match_threshold,
            "mean_match_similarity": round(
                sum(item["question_similarity"] for item in matches)
                / matched_count, 4) if matches else None,
        },
        "stance_agreement": {
            "numeric_pairs": numeric_pairs,
            "mean_abs_diff": round(mean_abs_diff, 4)
            if mean_abs_diff is not None else None,
            "mean_agreement": round(1.0 - mean_abs_diff / 2.0, 4)
            if mean_abs_diff is not None else None,
            "within_tolerance": within,
            "within_tolerance_rate": round(within / numeric_pairs, 4)
            if numeric_pairs else None,
            "same_sign_rate": round(same_sign / numeric_pairs, 4)
            if numeric_pairs else None,
            "pearson_r": _pearson(xs, ys),
            "tolerance": stance_tolerance,
        },
        "matches": matches,
        "unmatched_a": [row.id for i, row in enumerate(rows_a) if i not in used_a],
        "unmatched_b": [row.id for j, row in enumerate(rows_b) if j not in used_b],
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def build_final_rows(architecture: ArchitectureOutput,
                     coding: StanceCodingOutput) -> List[FinalRow]:
    by_id = {item.id: item for item in coding.codings}
    rows: List[FinalRow] = []
    for index, axis in enumerate(architecture.sub_axes, start=1):
        item = by_id[axis.id]
        rows.append(FinalRow(
            index=index,
            id=axis.id,
            question=axis.reverse_question,
            stance=item.stance,
            evidence=item.evidence,
            specific_details=tuple(axis.specific_details),
            ideological_salience=item.ideological_salience,
            claim_category=item.claim_category,
            salience_rationale=item.salience_rationale,
        ))
    return rows


def format_stance(value: Optional[float]) -> str:
    if value is None:
        return "NA"
    return f"{value:+.2f}"


def format_salience(value: Optional[float]) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.2f}"


def _md_cell(text: str) -> str:
    return collapse(text).replace("|", "\\|") or "—"


def render_final_table(rows: Sequence[FinalRow]) -> str:
    lines = [
        "| # | Reverse Question (Sub-axis) | Stance [-1, 1] | "
        "Salience [0, 1] | Category | Textual Evidence |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row.index} | {_md_cell(row.question)} | "
            f"{format_stance(row.stance)} | "
            f"{format_salience(row.ideological_salience)} | "
            f"{_md_cell(row.claim_category)} | {_md_cell(row.evidence)} |")
    return "\n".join(lines)


def _optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str):
        text = collapse(value).casefold()
        if text in NA_TOKENS:
            return None
        value = text.replace(",", ".")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _stance_vector_entry(item: Any) -> Tuple[Optional[float], Optional[float], str]:
    """Normalize a row/dict/tuple into (stance, salience, claim_category)."""

    if isinstance(item, Mapping):
        stance = item.get("stance")
        salience = item.get("ideological_salience")
        if salience is None:
            salience = item.get("salience")
        category = item.get("claim_category", item.get("category", ""))
    elif isinstance(item, (tuple, list)):
        stance = item[0] if len(item) > 0 else None
        salience = item[1] if len(item) > 1 else None
        category = item[2] if len(item) > 2 else ""
    elif isinstance(item, (int, float)) and not isinstance(item, bool):
        stance, salience, category = item, None, ""
    else:
        stance = getattr(item, "stance", None)
        salience = getattr(item, "ideological_salience", None)
        if salience is None:
            salience = getattr(item, "salience", None)
        category = (getattr(item, "claim_category", "")
                    or getattr(item, "category", ""))
    return (
        _optional_float(stance),
        _optional_float(salience),
        collapse(str(category or "")),
    )


def salience_summary(rows: Sequence[Any]) -> Dict[str, Any]:
    """Mean ideological salience and per-category counts for coding rows."""

    saliences: List[float] = []
    counts = {category: 0 for category in CLAIM_CATEGORIES}
    for row in rows:
        _stance, salience, category = _stance_vector_entry(row)
        if salience is not None:
            saliences.append(salience)
        if category in counts:
            counts[category] += 1
    return {
        "mean_ideological_salience": (
            round(sum(saliences) / len(saliences), 4)
            if saliences else None),
        "claim_category_counts": counts,
        "rows_with_salience": len(saliences),
        "total_rows": len(rows),
    }


def salience_weighted_stance_distance(
    vector_a: Sequence[Any],
    vector_b: Sequence[Any],
    *,
    category_weights: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """Salience-weighted stance distance/similarity between aligned vectors.

    Each item may be a ``FinalRow``/``StanceCoding``, a mapping with
    ``stance``/``ideological_salience``/``claim_category`` keys, or a tuple
    ``(stance, salience[, claim_category])``.  Vectors are paired by position
    (callers should align sub-axes first).  Pairs where either stance is NA
    are skipped.

    Effective weight is the row's ``ideological_salience`` (fallback 1.0 if
    missing, clamped to [0, 1]) multiplied by an optional per-category weight.
    Thus biographical/demographic rows with low salience are automatically
    down-weighted.  Distance is the weighted mean of ``|stance_a - stance_b|``
    in [0, 2]; similarity is ``1 - distance / 2`` in [0, 1].
    """

    if len(vector_a) != len(vector_b):
        raise ValueError(
            "stance vectors must have the same length: "
            f"{len(vector_a)} != {len(vector_b)}")
    weighted_sum = 0.0
    weight_total = 0.0
    abs_diffs: List[float] = []
    skipped_na = 0
    for item_a, item_b in zip(vector_a, vector_b):
        stance_a, salience_a, category_a = _stance_vector_entry(item_a)
        stance_b, salience_b, category_b = _stance_vector_entry(item_b)
        if stance_a is None or stance_b is None:
            skipped_na += 1
            continue
        diff = abs(stance_a - stance_b)
        abs_diffs.append(diff)
        salience = salience_a if salience_a is not None else salience_b
        base_weight = (1.0 if salience is None
                       else max(0.0, min(1.0, salience)))
        category = category_a or category_b
        multiplier = 1.0
        if category_weights is not None:
            try:
                multiplier = max(0.0, float(category_weights.get(category, 1.0)))
            except (TypeError, ValueError):
                multiplier = 1.0
        weight = base_weight * multiplier
        weighted_sum += weight * diff
        weight_total += weight
    unweighted_distance = (
        sum(abs_diffs) / len(abs_diffs) if abs_diffs else None)
    unweighted_similarity = (
        1.0 - unweighted_distance / 2.0
        if unweighted_distance is not None else None)
    if weight_total > 0.0:
        weighted_distance = weighted_sum / weight_total
        weighted_similarity = 1.0 - weighted_distance / 2.0
    else:
        weighted_distance = None
        weighted_similarity = None
    return {
        "weighted_distance": (
            round(weighted_distance, 4)
            if weighted_distance is not None else None),
        "weighted_similarity": (
            round(weighted_similarity, 4)
            if weighted_similarity is not None else None),
        "unweighted_distance": (
            round(unweighted_distance, 4)
            if unweighted_distance is not None else None),
        "unweighted_similarity": (
            round(unweighted_similarity, 4)
            if unweighted_similarity is not None else None),
        "numeric_pairs": len(abs_diffs),
        "skipped_na": skipped_na,
        "total_weight": round(weight_total, 4),
    }


def salience_weighted_stance_similarity(
    vector_a: Sequence[Any],
    vector_b: Sequence[Any],
    *,
    category_weights: Optional[Mapping[str, float]] = None,
) -> Optional[float]:
    """Convenience wrapper returning only the salience-weighted similarity."""

    return salience_weighted_stance_distance(
        vector_a, vector_b, category_weights=category_weights
    )["weighted_similarity"]


# ---------------------------------------------------------------------------
# Role instructions / prompt builders
# ---------------------------------------------------------------------------

COMMON_RULES = """You are one specialist in a high-precision Greek political-answer
transcription pipeline using Reverse-Question Framing.

The input is a free-form answer by a politician (May 10, 2023 Greek ERT
leaders' debate).  You are given ONLY the answer, without the original
question: every sub-axis must therefore be reconstructable from the answer
itself.  Write human-readable fields in the same language as the answer
(Greek for Greek input); keep all JSON keys and ids exactly as specified.

Reverse-Question Framing convention:
- A sub-axis is a closed Yes/No proposition phrased as a neutral question.
- Stance +1 means the speaker affirms/agrees with the proposition (YES);
  -1 means the speaker rejects/denies it (NO); intermediate values mean
  qualified/partial or conditional support/opposition.
- Phrase the question as the positive proposition being tested (for example,
  if the speaker says "I have never taught at a private university", ask
  "Has the speaker taught at a private university?" and code -1).
- Check the grammatical subject carefully: keep agency faithful to the quote
  (e.g., if colleges/teaching loads endanger PhD careers, do NOT write "Does
  the speaker endanger...").
- Never turn rhetorical insults, emotional tone or autobiographical ethos
  into policy stances; capture them in the separate framing/ethos list, not
  as policy rows.
- Preserve concrete role/status distinctions and mechanism terms verbatim
  (e.g., keep "υποψήφιος διδάκτορας" vs "μεταδιδάκτορας" distinct; keep
  standardized-textbook critiques or "αναβάπτιση" claims intact).
- Copy Greek quotes verbatim (accents, final sigma, punctuation); do not
  translate, paraphrase, transliterate or normalise quotes.
- Write all human-readable Greek values with Greek script only (Latin only for
  proper names/source terms such as CVC, Metropolitan, trust, funds exactly as
  in the answer; no English prose, Cyrillic or CJK characters).  Keep JSON
  descriptions concise (roughly 10-25 Greek words).
- Return ONE JSON object only, no markdown fences and no prose outside JSON.
"""

REFARMER_A_INSTRUCTIONS = COMMON_RULES + """
ROLE: Reframer A — Structural Reframing Specialist (Content & Policy).

Identify the main thematic axes and every explicit policy position, factual
claim, causal mechanism and named instrument/institution in the answer.
Capture the speaker's own assertions without inferring unstated opinions.
Keep concrete categories and mechanisms distinct (e.g., do not collapse
"υποψήφιος διδάκτορας" and "μεταδιδάκτορας" into one generic label, and
capture specific critiques like repetitive textbooks or rebranding claims).

Return exactly this JSON schema:
{
  "main_themes": ["theme 1", "..."],
  "explicit_positions": [
    {"claim": "concise paraphrase of the explicit claim",
     "evidence_quote": "verbatim contiguous Greek quote from the answer",
     "policy_domain": "education|economy|health|energy|institutions|other"}
  ],
  "policy_instruments": ["named instrument or mechanism, verbatim/paraphrase"],
  "factual_claims": ["autobiographical, empirical or institutional facts claimed"]
}
Use at least one theme and one explicit position.  Include secondary claims
and factual assertions (not only headline policies).  Do not output
rhetorical style analysis; Reframer B does that.
"""

REFARMER_B_INSTRUCTIONS = COMMON_RULES + """
ROLE: Reframer B — Pragmatics & Nuance Specialist.

Read the answer (and, if present, Reframer A's structural pass) with a focus
on what a purely policy/structural extraction might miss:
- explicit or implicit concessions and qualifications (for example "they may
  have very good teachers") — keep these tight and faithful to the exact
  wording so they can become their own atomic sub-axis;
- conditions, scope restrictions, exceptions and trade-offs;
- tensions/contradictions or shifts between rhetorical persona and claims;
- rhetorical framing, ethos, dual identity shifts (e.g. speaking as a
  professor vs party leader), emotive/evaluative language (e.g.
  "αποκρουστική") and irony;
- cross-thematic links (e.g. education -> health/energy/finance/funds);
- implicit stances that are strongly implied by the text.
Preserve exact Greek quotes in evidence_quote where possible.  Be concise:
at most 2–4 items per category, each description 10–25 Greek words; do not
write essays or repeat the same quote in several categories.

Return exactly this JSON schema (all keys required; use [] when nothing fits):
{
  "concessions": [{"description": "...", "evidence_quote": "..."}],
  "conditions": [{"description": "...", "evidence_quote": "..."}],
  "contradictions_or_tensions": [{"description": "...", "evidence_quote": "..."}],
  "rhetorical_framing": [{"description": "...", "evidence_quote": "..."}],
  "cross_thematic_links": [{"description": "...", "evidence_quote": "..."}],
  "implicit_stances": [{"description": "...", "evidence_quote": "..."}]
}
"""

ARCHITECT_DEQUANTIFICATION_RULE = """
Generalizability rule (CRITICAL for cross-speaker stance comparison):
- Strip exact numbers, budgets, timeframes, and branded program names out of
  `reverse_question`. Phrase each sub-axis as the simplest possible policy
  or factual stance question that ANY politician or digital twin could answer
  without matching one speaker's exact figure.
  * BAD:  "Does the speaker propose 10,000 hires of nurses/doctors over the next 4 years?"
  * GOOD: "Does the speaker propose hiring healthcare professionals?"
  * BAD:  "Does the plan renovate 156 regional health centers via the Recovery Fund?"
  * GOOD: "Does the speaker support upgrading/renovating public health infrastructure?"
  * BAD:  "Has the 'Fofi Gennimata' program diagnosed thousands of early breast cancers?"
  * GOOD: "Does the speaker support preventive screening programs?"
- Store the stripped exact figures, funding sources, and program names inside
  a separate `specific_details` list on each sub-axis so they remain available
  for factual/mechanism recall without breaking stance comparability.
"""

ARCHITECT_SELF_CONTAINMENT_RULE = """
Self-containment / de-contextualization rule (CRITICAL):
- Every `reverse_question` MUST be completely understandable on its own,
  WITHOUT seeing the original answer or surrounding questions.
- NEVER use unresolved pronouns, demonstratives, or vague referents such as
  "το εγχείρημα", "αυτό", "η ιστορία", "η πρόταση", "αυτοί", "τα μέτρα",
  "η μεταρρύθμιση" without explicitly naming what they refer to.
  * BAD:  "Σκοπεύει το εγχείρημα να φέρει το Χάρβαρντ στην Ελλάδα;"
  * GOOD: "Σκοπεύει η θέσπιση ιδιωτικών πανεπιστημίων στην Ελλάδα να φέρει
           κορυφαία ξένα ιδρύματα (τύπου Χάρβαρντ) στη χώρα;"
  * BAD:  "Επιτρέπει το ωράριό τους ακαδημαϊκή καριέρα;"
  * GOOD: "Επιτρέπει το ωράριο διδασκαλίας στα ιδιωτικά κολέγια στην Ελλάδα
           ακαδημαϊκή καριέρα σε νέους διδάκτορες;"
"""

ARCHITECT_INSTRUCTIONS = (
    COMMON_RULES + ARCHITECT_DEQUANTIFICATION_RULE
    + ARCHITECT_SELF_CONTAINMENT_RULE + """
ROLE: Reverse-Question Architect.

Merge Reframer A (content/policy) and Reframer B (pragmatics/nuance), remove
duplicates, split compound claims into single propositions, and phrase every
sub-axis as a neutral, closed-ended Yes/No reverse question in Greek.

Atomicity and orthogonality rules:
- One factual or policy proposition per question; split conjunctions that
  test two independent actions/facts into separate sub-axes.
- Dequantify every reverse_question (strip exact figures, budgets, timeframes
  and branded program names) and place the stripped details in the sub-axis
  `specific_details` list; use [] when there are none.
- Make every reverse_question self-contained (replace unresolved pronouns,
  demonstratives and vague referents with explicit named referents).
- No semantic overlaps or near-duplicates:
  * Do NOT create a second question that merely restates an earlier claim
    with an added adjective/noun (e.g., defending the public university vs
    defending it against "predators" -> keep ONE clean question).
  * When a general claim (e.g. "predatory funds") has named examples (e.g.
    CVC acquiring ΔΕΗ, Metropolitan/Υγεία), either keep only the atomic
    example questions with distinct entities OR keep one general question
    and explicitly note examples in rationale—do not duplicate the same
    claim three ways unless each tests a distinct verifiable fact.
- Preserve secondary concessions and specific mechanisms faithfully as their
  own clean sub-axes:
  * Keep a concession aligned strictly with its wording (e.g., "Can private
    colleges have very good teachers?" NOT "Do colleges offer substantial
    academic quality?").
  * Preserve specific categories/mechanisms verbatim (e.g., "υποψήφιοι
    διδάκτορες", "μεταδιδάκτορες", repetitive textbooks, rebranding/
    "αναβάπτιση" of existing colleges).
- Check grammatical agency so the subject of the reverse question matches
  who performs the action in the quote.
- Separate rhetorical ethos/framing/emotion from policy stances: do NOT turn
  pure insults, emotional intensity (e.g. "αποκρουστική"), or dual-identity
  ethos ("I speak as a professor, not a party leader") into policy questions.
  ALWAYS record them cleanly with verbatim Greek quotes in
  excluded_rhetorical_items so downstream reconstruction and auditing see
  that they were captured separately rather than lost.

Return exactly this JSON schema:
{
  "sub_axes": [
    {"id": "Q1", "reverse_question": "Greek closed question;",
     "rationale": "why this is atomic and grounded in the answer",
     "question_type": "policy|factual",
     "specific_details": ["exact figures, funding sources or program names stripped from the question"]}
  ],
  "deduplication_notes": "brief note on merges/splits",
  "excluded_rhetorical_items": [
    {"category": "ethos|emotion|identity_shift|insult",
     "description": "concise Greek description of the framing item",
     "evidence_quote": "verbatim Greek quote"}
  ]
}
Use ids Q1, Q2, ... in table order.  Prefer 8–16 sub-axes for a substantive
answer; do not omit concessions, specific mechanisms or cross-thematic links
and do not invent claims not grounded in the answer.  Every reverse_question
must end with Greek question mark ';' or '?'.
""")

STANCE_CODER_INSTRUCTIONS = COMMON_RULES + """
ROLE: Stance Coder [-1, 1].

For each reverse question in the architecture, code the speaker's stance
strictly from explicit textual evidence in the original answer.  Use the
whole [-1, 1] scale: +1.0 categorical yes/for; +0.5 qualified/partial yes;
0.0 explicitly balanced/neutral or neither; -0.5 qualified/partial no;
-1.0 categorical no/against.  Use NA (null, not 0) when the answer does not
address the proposition; never infer from general ideology.

Strict evidence-to-polarity alignment:
- The sign of stance MUST match the exact question asked relative to the
  quoted evidence.  Do NOT score a concession negatively just because the
  speaker opposes the broader policy (e.g., if the question asks whether
  colleges can have very good teachers and the quote says "μπορεί να έχει
  και πολύ καλούς δασκάλους", score +0.5 or +1.0, never -0.5).

Ideological salience and claim category (required for every row):
- ideological_salience: JSON float in [0.0, 1.0] measuring how strongly the
  sub-axis expresses a political/ideological direction, value judgment or
  policy preference rather than a biographical, demographic or neutral
  factual detail:
  * 0.0–0.2: biographical, demographic, or purely personal/incidental facts
    (e.g., "I have never taught at a private university").
  * 0.3–0.6: descriptive, empirical, or institutional observations without a
    direct policy prescription or clear ideological split (e.g., "The public
    university has existed for 150 years", "They hire PhDs for 25–30 hours
    per week").
  * 0.7–1.0: explicit political/ideological direction, normative stance, or
    policy preference (e.g., "Strengthening the public university is the
    only way", "Predatory funds threaten public goods", "I oppose the
    semi-market reform").
- claim_category: strictly one of "ideological_policy",
  "factual_institutional", "biographical_demographic".
- salience_rationale: one short sentence in Greek explaining why the row
  received that salience score in light of the surrounding questionnaire
  context.
- Context-aware sequential scoring rule: process the coding rows in
  architecture order Q1, Q2, ..., Qn.  For row Qn, evaluate
  ideological_salience using the cumulative questionnaire context up to Qn:
  the original answer plus the already-processed rows Q1 ... Q_{n-1}
  (their questions, stances, evidence, claim categories and saliences).  If
  a seemingly neutral factual claim becomes clearly instrumental to an
  ideological argument already established in Q1 ... Q_{n-1} (e.g., an
  example used to prove a systemic critique), adjust ideological_salience
  appropriately upward (typically into the 0.4–0.6 range) rather than
  scoring it in isolation at 0.0, and note that link briefly in
  salience_rationale.  Purely biographical/demographic statements that do
  not express a policy preference must stay low (0.0–0.2).
- ideological_salience is invariant under logical negation of the question;
  the Polarity Flip Test applies only to stance and negated_stance.
- ideological_salience may be null only when stance is null (NA); every
  numeric stance requires an ideological_salience float in [0.0, 1.0].

For each row, also run the Polarity Flip Test:
- write a clean logical negation of the same reverse question (negated_question);
- code negated_stance for that opposite proposition;
- for numeric stances the opposite score must be approximately -stance so
  that stance + negated_stance ≈ 0; if the proposition is NA, both are null.
- evidence must be a verbatim contiguous substring of the original answer
  (exact Greek), or "" when stance is null.

Return exactly this JSON schema:
{
  "codings": [
    {"id": "Q1", "reverse_question": "copy from architecture",
     "stance": 0.8, "evidence": "verbatim Greek excerpt",
     "negated_question": "Greek logical negation of the same proposition",
     "negated_stance": -0.8, "confidence": 0.9,
     "rationale": "brief justification",
     "ideological_salience": 0.85,
     "claim_category": "ideological_policy",
     "salience_rationale": "Σύντομη αιτιολόγηση στα ελληνικά."}
  ]
}
Include every architecture id exactly once, in the same order.  Do not add
new ids or omit any.  Stance values must be JSON numbers in [-1, 1] or null
for NA.  claim_category must be one of ideological_policy,
factual_institutional, biographical_demographic; ideological_salience must
be a JSON number in [0, 1] (or null only when stance is null).
"""

RECONSTRUCTOR_INSTRUCTIONS = """You reconstruct a Greek political answer from a
reverse-question table and its separate rhetorical-framing list ONLY.  You
will not see the original answer.

You receive: (1) a table of reverse questions, numeric stances (-1 to +1),
verbatim evidence quotes and each sub-axis's stored specific_details
(stripped figures, budgets, timeframes and program names), and (2)
excluded_rhetorical_items capturing the speaker's ethos, emotional tone and
identity framing.  Write a coherent
3–7 sentence Greek restatement of what the speaker believes AND how they
frame it, preserving every row's stance (including negative, qualified, NA
and concessions) and the rhetorical items' tone/meaning.  Do not add facts,
names or opinions that are not in the inputs.  Return ONE JSON object only:
{"reconstruction": "Greek reconstruction text"}.
"""

AUDITOR_INSTRUCTIONS = """You are the Big-Picture Auditor for a reverse-question
transcription of a Greek political answer.

You receive: (1) the original answer, (2) the final policy/factual table of
reverse questions, stance scores, verbatim evidence and per-sub-axis
specific_details (stripped figures/budgets/timeframes/program names kept
for recall), (3) the separate excluded_rhetorical_items list
(ethos/emotion/identity framing kept out of the policy table by design),
(4) a reconstruction written from (2)+(3), and (5) deterministic check
summaries.

Audit whether the combined representation ((2) + (3)) faithfully preserves
the full meaning of the original answer without omissions or distortion.
Explicitly check:
- anything important that was missed or flattened in EITHER (2) or (3)
  (do NOT penalize the policy table for omitting ethos/emotion if it is
  properly captured in excluded_rhetorical_items, and do NOT treat details
  preserved in specific_details as missing from the table);
- whether near-duplicate/overlapping sub-axes remain in (2) (including
  general-vs-example overlaps or adjective restatements);
- whether any stance sign contradicts its own quoted evidence;
- whether any obvious salience or claim-category misclassification occurs:
  flag purely biographical/demographic facts that received
  ideological_salience > 0.4, or core policy preferences that received
  ideological_salience < 0.5, listing each with its row id in
  salience_misclassifications (use [] if none);
- whether rhetorical ethos/framing was kept cleanly separated in (3) rather
  than leaking into (2) (ethos_separated_from_policy = true if separated);
- overall faithfulness and round-trip faithfulness (0..1).

Return exactly this JSON schema:
{
  "missed_points": ["specific omission, with Greek quote if possible"],
  "duplicates_remaining": ["specific duplicate/overlap pair if any"],
  "stance_evidence_mismatches": ["id + brief mismatch if any"],
  "salience_misclassifications": ["id + brief salience/category misclassification if any"],
  "ethos_separated_from_policy": true,
  "faithfulness_score": 0.0,
  "round_trip_faithfulness_score": 0.0,
  "summary": "brief audit report in English"
}
"""

ROLE_INSTRUCTIONS: Dict[str, str] = {
    "reframer_a": REFARMER_A_INSTRUCTIONS,
    "reframer_b": REFARMER_B_INSTRUCTIONS,
    "question_architect": ARCHITECT_INSTRUCTIONS,
    "stance_coder": STANCE_CODER_INSTRUCTIONS,
    "big_picture_auditor": AUDITOR_INSTRUCTIONS,
}

ROLE_PERSONAS: Dict[str, str] = {
    "reframer_a": (
        "A rigorous structural policy analyst who maps explicit claims, "
        "facts and instruments without inventing positions."),
    "reframer_b": (
        "A pragmatic discourse analyst alert to concessions, conditions, "
        "rhetorical framing and cross-thematic links."),
    "question_architect": (
        "A neutral survey-methodologist who writes atomic closed Yes/No "
        "questions and removes overlap."),
    "stance_coder": (
        "A conservative textual coder who scores only explicitly supported "
        "stances, verifies polarity, and rates ideological salience "
        "sequentially."),
    "big_picture_auditor": (
        "A skeptical fidelity auditor who checks omissions, duplicates, "
        "salience classification and separation of rhetoric from policy."),
}


def build_reframer_a_task(answer: str) -> str:
    return (
        "TASK: Run Reframer A (structural content & policy reframing) on the "
        "answer below.\n\nANSWER\n<<<\n"
        f"{answer.strip()}\n>>>\n\n"
        "Return only the Reframer A JSON object."
    )


def build_reframer_b_task(answer: str,
                          reframer_a: ReframerAOutput) -> str:
    return (
        "TASK: Run Reframer B (pragmatics & nuance) on the answer below. "
        "Reframer A's structural pass is supplied as context; focus on what "
        "it may have missed.\n\nANSWER\n<<<\n"
        f"{answer.strip()}\n>>>\n\n"
        "REFARMER A OUTPUT\n"
        f"{json.dumps(reframer_a.model_dump(), ensure_ascii=False, indent=2)}\n\n"
        "Return only the Reframer B JSON object."
    )


def build_architect_task(answer: str,
                         reframer_a: ReframerAOutput,
                         reframer_b: ReframerBOutput) -> str:
    return (
        "TASK: Run the Reverse-Question Architect: merge the two reframing "
        "passes into a clean atomic sub-axis table.\n\nANSWER\n<<<\n"
        f"{answer.strip()}\n>>>\n\n"
        "REFARMER A — CONTENT & POLICY\n"
        f"{json.dumps(reframer_a.model_dump(), ensure_ascii=False, indent=2)}\n\n"
        "REFARMER B — PRAGMATICS & NUANCE\n"
        f"{json.dumps(reframer_b.model_dump(), ensure_ascii=False, indent=2)}\n\n"
        "Return only the Architecture JSON object."
    )


def build_stance_coder_task(answer: str,
                            architecture: ArchitectureOutput) -> str:
    return (
        "TASK: Run the Stance Coder and Polarity Flip Test for every "
        "reverse-question sub-axis.\n\nORIGINAL ANSWER\n<<<\n"
        f"{answer.strip()}\n>>>\n\n"
        "SUB-AXIS ARCHITECTURE\n"
        f"{json.dumps(architecture.model_dump(), ensure_ascii=False, indent=2)}\n\n"
        "Return only the Stance Coding JSON object."
    )


def render_rhetorical_items(items: Sequence[RhetoricalItem]) -> str:
    if not items:
        return "[]"
    return json.dumps(
        [item.model_dump() for item in items], ensure_ascii=False, indent=2)


def render_specific_details(rows: Sequence[FinalRow]) -> str:
    lines: List[str] = []
    for row in rows:
        details = tuple(getattr(row, "specific_details", ()) or ())
        if details:
            lines.append(f"- {row.id}: " + "; ".join(collapse(item)
                                                      for item in details))
    return "\n".join(lines) if lines else "None."


def build_reconstructor_task(
    rows: Sequence[FinalRow],
    excluded_rhetorical_items: Optional[Sequence[RhetoricalItem]] = None,
) -> str:
    table = render_final_table(rows)
    details = render_specific_details(rows)
    rhetoric = render_rhetorical_items(excluded_rhetorical_items or [])
    return (
        "TASK: Reconstruct the speaker's answer from ONLY the table (including "
        "its stored specific_details) and the separated rhetorical-framing "
        "list below. Do not use outside knowledge; do not ask for the "
        "original text.\n\n"
        f"{table}\n\n"
        "SUB-AXIS SPECIFIC DETAILS (exact figures, budgets, timeframes and "
        "program names stripped from reverse_question and retained per "
        "sub-axis)\n"
        f"{details}\n\n"
        "EXCLUDED RHETORICAL ITEMS (ethos / emotion / identity framing kept "
        "separate from the policy table)\n"
        f"{rhetoric}\n\n"
        "Return only {\"reconstruction\": \"...\"} in Greek."
    )


def build_auditor_task(
    answer: str,
    rows: Sequence[FinalRow],
    reconstruction: str,
    checks: Mapping[str, Any],
    excluded_rhetorical_items: Optional[Sequence[RhetoricalItem]] = None,
) -> str:
    table = render_final_table(rows)
    details = render_specific_details(rows)
    rhetoric = render_rhetorical_items(excluded_rhetorical_items or [])
    return (
        "TASK: Audit the combined reverse-question table, stored "
        "specific_details and separated rhetorical-framing list for fidelity."
        "\n\n"
        "ORIGINAL ANSWER\n<<<\n"
        f"{answer.strip()}\n>>>\n\n"
        "FINAL POLICY/FACTUAL TABLE\n"
        f"{table}\n\n"
        "SUB-AXIS SPECIFIC DETAILS (exact figures, budgets, timeframes and "
        "program names stripped from reverse_question and retained per "
        "sub-axis)\n"
        f"{details}\n\n"
        "EXCLUDED RHETORICAL ITEMS (ethos / emotion / identity framing kept "
        "out of the policy table by design)\n"
        f"{rhetoric}\n\n"
        "ROUND-TRIP RECONSTRUCTION (generated from table + specific details + "
        "rhetorical list only)\n<<<\n"
        f"{reconstruction.strip()}\n>>>\n\n"
        "DETERMINISTIC CHECKS\n"
        f"{json.dumps(checks, ensure_ascii=False, indent=2)}\n\n"
        "Return only the Audit Report JSON object."
    )


__all__ = [
    "AUDITOR_INSTRUCTIONS",
    "ARCHITECT_DEQUANTIFICATION_RULE",
    "ARCHITECT_INSTRUCTIONS",
    "ARCHITECT_SELF_CONTAINMENT_RULE",
    "ArchitectureOutput",
    "CLAIM_CATEGORIES",
    "AuditOutput",
    "DUPLICATE_QUESTION_THRESHOLD",
    "FinalRow",
    "INTER_PERSONA_MATCH_THRESHOLD",
    "NuanceItem",
    "POLARITY_TOLERANCE",
    "RECONSTRUCTOR_INSTRUCTIONS",
    "REFARMER_A_INSTRUCTIONS",
    "REFARMER_B_INSTRUCTIONS",
    "ROLE_INSTRUCTIONS",
    "ROLE_LABELS",
    "ROLE_ORDER",
    "ROLE_PERSONAS",
    "ReconstructionOutput",
    "RhetoricalItem",
    "ReframerAOutput",
    "ReframerAPosition",
    "ReframerBOutput",
    "ReverseQuestionError",
    "STANCE_CODER_INSTRUCTIONS",
    "StanceCoding",
    "StanceCodingOutput",
    "SubAxis",
    "atomicity_report",
    "build_architect_task",
    "build_auditor_task",
    "build_final_rows",
    "build_reframer_a_task",
    "build_reframer_b_task",
    "build_reconstructor_task",
    "build_stance_coder_task",
    "clean_greek_text",
    "collapse",
    "cosine_tokens",
    "find_duplicate_question_pairs",
    "format_salience",
    "format_stance",
    "inter_persona_agreement",
    "jaccard_sets",
    "language_fidelity_issues",
    "greek_letter_ratio",
    "negate_greek_question",
    "normalize_greek",
    "nuance_coverage_report",
    "parse_json_payload",
    "polarity_flip_check",
    "render_final_table",
    "render_rhetorical_items",
    "render_specific_details",
    "round_trip_check",
    "question_similarity",
    "salience_summary",
    "salience_weighted_stance_distance",
    "salience_weighted_stance_similarity",
    "semantic_similarity",
    "strip_code_fences",
    "strip_think",
    "validate_architecture",
    "validate_audit",
    "validate_coding_payload",
    "validate_evidence_verbatim",
    "validate_reframer_a",
    "validate_reframer_b",
    "validation_message",
    "word_tokens",
]
