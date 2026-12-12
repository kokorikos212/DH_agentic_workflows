"""Deterministic policy-entity query distillation for persona-memory search.

A journalistic or peer question often wraps its policy substance in
conversational framing or a metaphor ("the bill at the tavern").  Embedding
the raw question lets ``bge-m3`` match the metaphor's everyday vocabulary
instead of the policy instruments the reply must engage.  This module keeps a
curated Greek policy lexicon, drops metaphor clauses, and returns a compact
retrieval query of mechanisms and institutional terms.

The extractor is deterministic and offline; no model call is made.  It is
deliberately conservative: when no policy term is recognised, it falls back to
content words with stopwords removed rather than returning an empty query.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List, Tuple

#: Multiword instruments first; matching is accent- and case-insensitive.
POLICY_PHRASES: Tuple[str, ...] = (
    "αναλυτική κοστολόγηση", "κοστολόγηση προγράμματος",
    "δημοσιονομικό κόστος", "ετήσιο κόστος", "μέτρα ελάφρυνσης",
    "κοινωνικό κράτος", "κράτος δικαίου", "δημόσια διοίκηση",
    "θεσμική λογοδοσία", "ανεξαρτησία της δικαιοσύνης",
    "δημόσιοι υπάλληλοι", "αύξηση μισθών", "κατώτατος μισθός",
    "συλλογικές συμβάσεις", "13η σύνταξη", "επαναφορά 13ης σύνταξης",
    "προσωπική διαφορά", "φορολόγηση υπερκερδών", "έκτακτη φορολόγηση",
    "προστασία πρώτης κατοικίας", "πρώτη κατοικία", "κόκκινα δάνεια",
    "δημόσια ΔΕΗ", "δημόσια περιουσία", "κατάργηση ΕΒΕ",
    "ελάχιστη βάση εισαγωγής", "δημόσια εκπαίδευση",
    "δημόσια πανεπιστήμια", "ιδιωτικά πανεπιστήμια",
    "εθνικό σύστημα υγείας", "πρωτοβάθμια φροντίδα",
    "δημόσια νοσοκομεία", "εξωτερική πολιτική", "εθνική άμυνα",
    "αμυντικές δαπάνες", "εθνική κυριαρχία", "θαλάσσια σύνορα",
    "ευρωπαϊκή ένωση", "ταμείο ανάκαμψης", "ευρωπαϊκά κονδύλια",
    "ενεργειακή ασφάλεια", "ενεργειακή φτώχεια",
    "ανανεώσιμες πηγές", "φυσικό αέριο", "πυρηνική ενέργεια",
    "τιμές ενέργειας", "κλιματική αλλαγή", "φοιτητική στέγη",
    "νέα γενιά", "ανεργία των νέων", "αγροτική παραγωγή",
    "κόστος ζωής", "αγοραστική δύναμη", "έμμεσοι φόροι",
    "άμεσοι φόροι", "ειδικός φόρος κατανάλωσης",
    "δημοσιονομική σταθερότητα", "δημοσιονομικός χώρος",
    "δημόσιο χρέος", "προεκλογικό πρόγραμμα",
    "χρηματοπιστωτικό σύστημα", "δημόσιες επιχειρήσεις",
    "μικρομεσαίες επιχειρήσεις", "ηλεκτρονική διακυβέρνηση",
    "εκλογικό σύστημα", "απλή αναλογική", "συνταγματική αναθεώρηση",
    "κυβέρνηση συνεργασίας",
)

POLICY_TERMS: Tuple[str, ...] = (
    "κοστολόγηση", "πρόγραμμα", "μέτρα", "μεταρρυθμίσεις", "δεσμεύσεις",
    "μισθοί", "συντάξεις", "επιδόματα", "ΕΚΑΣ", "ασφαλιστικό",
    "φορολογία", "φοροδιαφυγή", "ΦΠΑ", "ΕΝΦΙΑ", "υπερκέρδη",
    "ΔΕΗ", "ΕΒΕ", "funds", "servicers", "δάνεια", "τράπεζες",
    "χρέος", "πλεόνασμα", "προϋπολογισμός", "δαπάνες", "έσοδα",
    "επενδύσεις", "ανάπτυξη", "παραγωγικότητα", "ανταγωνιστικότητα",
    "ανεργία", "πληθωρισμός", "ακρίβεια", "τιμές", "τρόφιμα",
    "ενέργεια", "ρεύμα", "καύσιμα", "θέρμανση", "λιγνίτης",
    "περιβάλλον", "βιοποικιλότητα", "βιωσιμότητα",
    "υγεία", "παιδεία", "σχολεία", "πανεπιστήμια", "νοσοκομεία",
    "στέγαση", "ενοίκια", "νέοι", "δημογραφικό", "οικογένεια",
    "μετανάστευση", "προσφυγικό", "τουρισμός", "ναυτιλία",
    "εξαγωγές", "αγρότες", "ΟΠΕΚΕΠΕ", "επιδοτήσεις",
    "ιδιωτικοποίηση", "ιδιωτικοποιήσεις", "διαφάνεια", "υποκλοπές",
    "θεσμοί", "δικαιοσύνη", "Σύνταγμα", "δημοκρατία",
    "Τουρκία", "ΑΟΖ", "ΝΑΤΟ", "ΕΕ", "ΔΝΤ", "ΕΚΤ", "ΕΣΠΑ", "ΔΕΘ",
    "γραφειοκρατία", "ψηφιοποίηση", "κυβέρνηση", "αντιπολίτευση",
    "εκλογές", "πόλεμος", "ειρήνη", "κρίση",
)

#: Clause markers that signal conversational framing rather than policy
#: substance.  A clause carrying one of these is dropped when it also lacks a
#: strong policy term.
METAPHOR_MARKERS: Tuple[str, ...] = (
    "ταβέρνα", "ταβερνιάρης", "λογαριασμός", "φαγητό", "μενού", "πιάτο",
    "κουζίνα", "σερβίρει", "ποτήρι", "τραπέζι", "αυτιά", "παραμύθι",
    "σουβλάκι", "καφενείο", "μαγειρεύει", "σερβιτόρος",
)

_STRONG_TERMS = frozenset(
    term for term in POLICY_TERMS
    if term in {"κοστολόγηση", "πρόγραμμα", "μέτρα", "μισθοί", "συντάξεις",
                "φορολογία", "ΦΠΑ", "υπερκέρδη", "δαπάνες", "έσοδα",
                "προϋπολογισμός", "χρέος", "πλεόνασμα"}
)

_GREEK_STOPWORDS = frozenset("""
και να το η ο οι τα των την της του σε με για που πως ως από αλλά ή αν όταν
είναι είχε έχει θα δεν μην σας μας μου σου τι ποιος ποια πόσο πώς γιατί επειδή
λοιπόν τώρα σήμερα χθες αύριο κύριε πρόεδρε συνάδελφοι ευχαριστώ παρακαλώ
μάλιστα δηλαδή όμως επίσης μόνο πολύ πιο λιγότερο περισσότερο κανείς κάποιος
όλα αυτό αυτά εκείνο εδώ εκεί πριν μετά μέχρι κατά μεταξύ χωρίς υπό πάνω κάτω
μέσα έξω μπορεί πρέπει θέλω θέλουμε κάνει κάνετε κάνουμε λέτε λέμε είπατε
ξέρω ξέρετε φαντάζομαι περιμένατε δώσατε δώσαμε πήρατε πήραμε
""".split())

_EN_STOPWORDS = frozenset("""
the a an and or of to in on for with without by from is are was were be been
this that these those it its as at not no yes do does did have has had will
would can could should may might must we you they he she i our your their
""".split())

_METAPHOR_WORDS = frozenset(METAPHOR_MARKERS)
_WORD_RE = re.compile(r"[A-Za-zΑ-Ωα-ωΆ-Ώά-ώ0-9]+(?:['’\-][A-Za-zΑ-Ωα-ωΆ-Ώά-ώ0-9]+)*")
_NUMBER_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:%|δισ\.?|εκατ\.?|ευρώ|μονάδες)?", re.IGNORECASE)
_CLAUSE_SPLIT = re.compile(r"(?<=[.!;!?·])\s+|\n+")

#: Light Greek suffix stripping for inflection-tolerant term matching.  The
#: folded text uses normal sigma, so the suffixes do too.
_SUFFIXES = (
    "οτητεσ", "οτητα", "ματοσ", "ματα", "ουμε", "ουν", "ουσ", "εισ", "εσ",
    "ων", "ου", "ησ", "ασ", "οι", "αι", "οσ", "ο", "η", "α", "ι", "σ", "ύ",
)


def _tokens(text: str) -> List[str]:
    return [token for token in _WORD_RE.findall(_fold(text)) if token]


def _stem(token: str) -> str:
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def _content_stems(term: str) -> List[str]:
    return [_stem(token) for token in _tokens(term)
            if token not in _GREEK_STOPWORDS and token not in _EN_STOPWORDS]


def _fold(text: str) -> str:
    """Case- and accent-fold Greek/Latin text for matching."""
    value = unicodedata.normalize("NFD", str(text or ""))
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = value.replace("ς", "σ").casefold()
    return re.sub(r"\s+", " ", value).strip()


def _term_pattern(term: str) -> re.Pattern[str]:
    folded = _fold(term)
    return re.compile(rf"(?<![\w]){re.escape(folded)}(?![\w])")


_PHRASE_PATTERNS = tuple(
    (phrase, _term_pattern(phrase)) for phrase in POLICY_PHRASES)
_TERM_PATTERNS = tuple(
    (term, _term_pattern(term)) for term in POLICY_TERMS)


def _clauses(text: str) -> List[str]:
    return [part.strip() for part in _CLAUSE_SPLIT.split(str(text or ""))
            if part.strip()]


def _clean_clauses(text: str) -> List[str]:
    """Drop clauses that are metaphor framing without policy substance."""
    kept: List[str] = []
    for clause in _clauses(text):
        folded = _fold(clause)
        if any(marker in folded for marker in METAPHOR_MARKERS):
            if not any(term in folded for term in _STRONG_TERMS):
                continue
        kept.append(clause)
    return kept


def _position(term: str, pattern: re.Pattern[str], folded: str,
              stems: List[str]) -> Optional[int]:
    """Exact match position, else the first content-stem occurrence."""
    match = pattern.search(folded)
    if match is not None:
        return match.start()
    needed = _content_stems(term)
    if needed and all(stem in stems for stem in needed):
        return stems.index(needed[0])
    return None


def policy_terms(text: str) -> Tuple[str, ...]:
    """Recognised policy phrases/terms in *text*, in first-appearance order.

    Matching is inflection-tolerant: a phrase counts when all its content
    stems occur in the clause, so "κατώτατου μισθού" matches the canonical
    "κατώτατος μισθός" and "13ης σύνταξης" matches "13η σύνταξη".
    """
    cleaned = " ".join(_clean_clauses(text))
    folded = _fold(cleaned)
    stems = [_stem(token) for token in _WORD_RE.findall(folded)]
    found: List[Tuple[int, str]] = []
    seen: set[str] = set()
    for phrase, pattern in _PHRASE_PATTERNS:
        position = _position(phrase, pattern, folded, stems)
        if position is None:
            continue
        key = _fold(phrase)
        if key in seen:
            continue
        seen.add(key)
        found.append((position, phrase))
    for term, pattern in _TERM_PATTERNS:
        position = _position(term, pattern, folded, stems)
        if position is None:
            continue
        key = _fold(term)
        if key in seen:
            continue
        # A single term already covered by a longer phrase is redundant,
        # including when inflection differs (μισθοί inside αύξηση μισθών).
        term_stems = set(_content_stems(term))
        if any(term_stems and term_stems <= set(_content_stems(phrase))
               for _, phrase in found):
            continue
        if any(key in _fold(phrase) for _, phrase in found):
            continue
        seen.add(key)
        found.append((position, term))
    found.sort(key=lambda item: item[0])
    return tuple(term for _, term in found)


def _fallback_terms(text: str, limit: int = 16) -> Tuple[str, ...]:
    cleaned = " ".join(_clean_clauses(text))
    folded = _fold(cleaned)
    tokens = []
    for token in _WORD_RE.findall(folded):
        token = token.strip("-_")
        if len(token) < 4:
            continue
        if token in _GREEK_STOPWORDS or token in _EN_STOPWORDS:
            continue
        if token in _METAPHOR_WORDS:
            continue
        if token not in tokens:
            tokens.append(token)
        if len(tokens) >= limit:
            break
    return tuple(tokens)


def _number_terms(text: str) -> Tuple[str, ...]:
    values = []
    for match in _NUMBER_RE.finditer(str(text or "")):
        value = " ".join(match.group(0).split()).strip(" .,;")
        has_unit = bool(re.search(
            r"(?:%|δισ|εκατ|ευρώ|μονάδες)", value, re.IGNORECASE))
        if (has_unit or len(value) >= 4) and value not in values:
            values.append(value)
    return tuple(values)


def distill_policy_query(query: str, *, max_terms: int = 24) -> str:
    """Return a compact policy-focused retrieval query.

    The raw question is never returned verbatim when it carries a recognised
    metaphor clause.  If no policy term is found, a stopword-filtered content
    fallback keeps retrieval useful.  An empty/blank query returns "".
    """
    raw = str(query or "").strip()
    if not raw:
        return ""
    terms = list(policy_terms(raw))
    numbers = _number_terms(" ".join(_clean_clauses(raw)))
    if len(terms) < 2:
        terms.extend(_fallback_terms(raw))
    # Numbers last: they are useful anchors but should not crowd out mechanisms.
    terms.extend(number for number in numbers if number not in terms)
    deduped = list(dict.fromkeys(term for term in terms if term.strip()))
    return " ".join(deduped[:max_terms])


__all__ = [
    "METAPHOR_MARKERS",
    "POLICY_PHRASES",
    "POLICY_TERMS",
    "distill_policy_query",
    "policy_terms",
]
