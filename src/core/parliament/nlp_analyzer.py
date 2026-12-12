"""Deterministic NER and stylometry for the Screen-2 analyst workbench.

The module is the single analysis surface behind three consumers:

* the ``/api/search/nlp/*`` endpoints used by the three-panel React UI,
* the ``inspect_speech_nlp`` / ``analyze_query_slice_nlp`` /
  ``compare_speakers_nlp`` agent tools, and
* the matching ``talos-operator`` MCP tools.

NER is hybrid and deliberately degradeable.  stanza supplies statistical
PER/ORG/LOC spans when its language model is available; a curated
Greek/English pattern layer supplies LAW/NUM spans and fills the gaps when
stanza is missing.  Overlaps are resolved deterministically so the annotated
HTML and the aggregated table always describe the same spans.

The annotated HTML is built with :func:`html.escape` around every slice of
speech text.  The only markup the renderer emits is the entity ``<mark>``
wrapper, which makes the string safe to inject with
``dangerouslySetInnerHTML`` in the workbench.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import threading
import time
import unicodedata
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import frontmatter
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from ..runtime import apply_torch_threads
from .personas.mining import (
    EnglishStyleMetrics,
    StyleMetrics,
    compute_english_style_metrics,
    compute_greek_style_metrics,
    compute_style_metrics,
)

logger = logging.getLogger("talos.parliament.nlp")

#: Labels the UI colours.  stanza's MISC class is deliberately dropped: it
#: is too noisy to sit beside a legal-instrument or number span.
ENTITY_LABELS = ("PER", "ORG", "LOC", "LAW", "NUM")
_LABEL_PRIORITY = {"LAW": 50, "ORG": 40, "PER": 35, "LOC": 30, "NUM": 20}
_LABEL_TITLE = {
    "PER": "Person",
    "ORG": "Organisation",
    "LOC": "Location",
    "LAW": "Law / measure",
    "NUM": "Number / date",
}

#: Per-speech text retained for annotated HTML.  Full speeches are normally
#: far below this; the cap only protects a runaway record.
_MAX_TEXT_CHARS = 24_000
#: Total annotated text across one bundle.
_MAX_BUNDLE_TEXT_CHARS = 180_000
_MAX_ENTITIES = 900
_MAX_ENTITY_ROWS = 80
_MAX_SPEECHES = 16
_MAX_RETRIEVED_PER_AGENT = 10

_FALSY = frozenset({"0", "false", "no", "off"})
_GREEK_RE = re.compile(r"[Ͱ-Ͽἀ-῿]")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")
#: Punctuation that may trail a regex match but is not part of the entity.
#: A final period is handled separately because abbreviations such as
#: ``ΕΛ.ΑΣ.`` and ``Ν.Δ.`` legitimately end with one.
_TRIM_TRAILING = " \t\r\n-–—,;:·"
_ACRONYM_RE = re.compile(
    r"(?:[A-ZΑ-ΩΆΈΉΊΌΎΏ]{1,4}\.){2,}", re.UNICODE)


def _trim_entity_bounds(text: str, start: int, end: int) -> Tuple[int, int]:
    """Trim whitespace/trailing punctuation and return adjusted offsets.

    Keeping the offsets in lockstep with the surface is what lets the UI
    trust ``transcript[start:end] == entity.text`` and anchor minimap ticks
    to the same character positions as the inline ``<mark>`` elements.
    """
    while start < end and text[start].isspace():
        start += 1
    while end > start and (text[end - 1].isspace()
                           or text[end - 1] in _TRIM_TRAILING):
        end -= 1
    if end > start and text[end - 1] == ".":
        surface = text[start:end]
        if not _ACRONYM_RE.fullmatch(surface):
            end -= 1
            while end > start and text[end - 1] in _TRIM_TRAILING:
                end -= 1
    return start, end


# ── schemas ─────────────────────────────────────────────────────────────────


class EntitySpan(BaseModel):
    """One labelled surface span in one speech."""

    model_config = ConfigDict(populate_by_name=True)

    speech_id: str = ""
    label: str
    text: str = Field(validation_alias=AliasChoices("text", "entity"))
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    source: str = "regex"
    confidence: float = 1.0

    @property
    def entity(self) -> str:
        return self.text


class EntityTableRow(BaseModel):
    """Aggregated occurrences of one surface form and label."""

    model_config = ConfigDict(populate_by_name=True)

    text: str = Field(
        validation_alias=AliasChoices("text", "entity", "surface"))
    label: str
    count: int
    speech_ids: List[str] = Field(default_factory=list)
    speakers: List[str] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list)

    @property
    def entity(self) -> str:
        """Compatibility alias for callers that name the column ``entity``."""
        return self.text


class StylometryCell(BaseModel):
    speaker_id: str
    display_name: str
    value: float
    baseline: Optional[float] = None
    delta: Optional[float] = None
    #: ``persona`` when the delta uses the mined persona baseline;
    #: ``none`` when no baseline exists.  A future corpus fallback would use
    #: ``corpus``.  Consumers must not render a missing baseline as zero.
    baseline_scope: str = "none"


class StylometryTableRow(BaseModel):
    metric: str
    label: str
    unit: str = "rate"
    engine: str = "regex"
    values: List[StylometryCell] = Field(default_factory=list)

    @property
    def metric_name(self) -> str:
        """Compatibility alias for report code that calls the key a name."""
        return self.metric


class AnnotatedSpeech(BaseModel):
    speech_id: str
    speaker_id: str = ""
    speaker_name: str = ""
    session_date: str = ""
    session_title: str = ""
    text: str
    html: str
    char_count: int = 0


class NlpAnalysisBundle(BaseModel):
    ok: bool
    error: Optional[str] = None
    scope: str = "empty"
    query: str = ""
    agent_ids: List[str] = Field(default_factory=list)
    speech_count: int = 0
    speech_ids: List[str] = Field(default_factory=list)
    entity_table: List[EntityTableRow] = Field(default_factory=list)
    stylometry: List[StylometryTableRow] = Field(default_factory=list)
    annotated_speeches: List[AnnotatedSpeech] = Field(default_factory=list)
    entities: List[EntitySpan] = Field(default_factory=list)
    engine: str = "regex"
    warnings: List[str] = Field(default_factory=list)
    generated_at: str = ""

    @property
    def entity_rows(self) -> List[EntityTableRow]:
        return self.entity_table

    @property
    def stylometry_table(self) -> List[StylometryTableRow]:
        return self.stylometry


# ── language terminology ────────────────────────────────────────────────────

_GREEK_CAP = "Α-ΩΆΈΉΊΌΎΏ"
_GREEK_LOW = "α-ωάέήίόύώϊϋΐΰ"
_LATIN_CAP = "A-Z"
_LATIN_LOW = "a-z"

#: Canonical organisation surfaces and abbreviations.  Inflected forms are
#: *not* enumerated here: the structural candidate pass below captures them
#: and classifies the tokens against the stem tables.  Exhaustive Greek
#: inflection belong in those O(1) tables, not in one large regex.
_GREEK_ORGS = (
    "Ευρωπαϊκή Ένωση", "Ευρωπαϊκή Επιτροπή", "Ευρωπαϊκό Κοινοβούλιο",
    "Ευρωπαϊκό Συμβούλιο", "Συμβούλιο της Ευρώπης",
    "Οργανισμός Ηνωμένων Εθνών", "Ηνωμένα Έθνη",
    "Διεθνές Νομισματικό Ταμείο", "Παγκόσμια Τράπεζα",
    "Παγκόσμιος Οργανισμός Υγείας", "ΝΑΤΟ", "ΟΗΕ", "ΔΝΤ", "ΕΕ", "Ε.Ε.",
    "ΕΛ.ΑΣ.", "Ελληνική Αστυνομία", "Λιμενικό Σώμα", "Πυροσβεστική",
    "Βουλή των Ελλήνων", "Υπουργικό Συμβούλιο", "Γενική Γραμματεία",
    "Ανεξάρτητη Αρχή", "ΝΔ", "Ν.Δ.", "ΣΥΡΙΖΑ",
    "Συνασπισμός Ριζοσπαστικής Αριστεράς",
    "Κομμουνιστικό Κόμμα Ελλάδας", "ΚΚΕ", "ΠΑΣΟΚ",
    "Δημοκρατική Συμπαράταξη", "Κίνημα Αλλαγής", "Χρυσή Αυγή",
    "Ανεξάρτητοι Έλληνες", "ΑΝΕΛ", "Το Ποτάμι", "Ένωση Κεντρώων",
    "Ελληνική Λύση", "Πλεύση Ελευθερίας", "Σπαρτιάτες", "Νίκη",
    "Φωνή Λογικής",
)
_GREEK_LOCS = (
    "Ελλάδα", "Ελληνική Δημοκρατία", "Αθήνα", "Θεσσαλονίκη", "Πάτρα",
    "Ηράκλειο", "Πειραιάς", "Βόρεια Ελλάδα", "Νότια Ελλάδα", "Κρήτη",
    "Κύπρος", "Τουρκία", "Βουλγαρία", "Αλβανία", "Βόρεια Μακεδονία",
    "Ευρώπη", "Μεσόγειος", "Αιγαίο", "Ιόνιο", "Βρυξέλλες", "Στρασβούργο",
    "Ουκρανία", "Ρωσία", "Γερμανία", "Γαλλία", "Ιταλία", "Ισπανία",
)
_LATIN_ORGS = (
    "European Union", "European Commission", "European Parliament",
    "European Council", "Council of Europe", "United Nations", "NATO",
    "International Monetary Fund", "World Bank", "World Health Organization",
    "World Trade Organization", "European Central Bank", "Eurogroup",
    "United States Congress", "House of Representatives", "European Court of Justice",
)
_LATIN_LOCS = (
    "Greece", "Hellenic Republic", "Athens", "Thessaloniki", "Patras",
    "Crete", "Cyprus", "Turkey", "Bulgaria", "Albania", "North Macedonia",
    "Europe", "Mediterranean", "Aegean", "Ionian", "Brussels", "Strasbourg",
    "Ukraine", "Russia", "Germany", "France", "Italy", "Spain", "United States",
    "United Kingdom",
)

#: Common sentence-initial or institutional words the generic person-name
#: pattern must not promote to PER.
_PER_STOPWORDS = frozenset({
    "κύριε", "κυρία", "κύριος", "κυρίες", "κύριοι", "αξιότιμε", "αξιότιμη",
    "αγαπητέ", "αγαπητή", "συνάδελφε", "συνάδελφοι", "πρόεδρε", "πρόεδρος",
    "ελλάδα", "ελληνική", "ελληνικό", "ελληνικός", "ευρώπη", "ευρωπαϊκή",
    "ευρωπαϊκό", "ευρωπαϊκός", "βουλή", "κοινοβούλιο", "επιτροπή", "κυβέρνηση",
    "υπουργείο", "άρθρο", "νόμος", "νόμου", "συνθήκη", "κανονισμός", "οδηγία",
    "απόφαση", "κράτος", "κράτη", "χώρα", "χώρες", "λαός", "πολίτες",
    "κύριο", "κύρια", "θέμα", "σήμερα", "χθες", "αύριο", "όμως", "επίσης",
    "ωστόσο", "επομένως", "συνεπώς", "δηλαδή", "μάλιστα", "βεβαίως",
    "mr", "mrs", "ms", "dr", "prof", "president", "commissioner", "speaker",
    "chair", "the", "this", "that", "these", "those", "however", "therefore",
    "and", "of", "for", "with", "from", "de", "van", "von", "der",
    "europe", "greece", "european", "parliament", "commission", "council",
    "government", "ministry", "article", "law", "treaty", "regulation",
})

_HONORIFIC_WORDS = frozenset({
    "κ.", "κος", "κα.", "κυρία", "κύριε", "κύριος", "αξιότιμε", "αξιότιμη",
    "συνάδελφε", "mr", "mrs", "ms", "dr", "prof", "president",
    "commissioner",
})

#: Generic institution/region vocabulary.  These words can appear in a
#: capitalised run, but they never make that run a person's name; the
#: ORG/LOC rules own those phrases.
_INSTITUTION_WORDS = frozenset({
    "υπουργείο", "υπουργείου", "πανεπιστήμιο", "πανεπιστημίου", "τράπεζα",
    "τράπεζας", "οργανισμός", "οργανισμού", "ίδρυμα", "ιδρύματος",
    "εταιρεία", "εταιρείας", "σύλλογος", "σωματείο", "επιτροπή",
    "επιτροπής", "αρχή", "αρχής", "υπηρεσία", "υπηρεσίας", "μηχανισμός",
    "μηχανισμού", "περιφέρεια", "περιφέρειας", "δήμος", "δήμου",
    "γραμματεία", "γραμματείας", "ειδική", "ειδικός", "ευρωπαϊκή",
    "ευρωπαϊκός", "ευρωπαϊκού", "ελληνική", "ελληνικός", "εθνική",
    "εθνικός", "γενική", "γενικός", "κεντρική", "διεθνής", "διεθνές",
    "παγκόσμια", "παγκόσμιος", "βόρεια", "βόρειας", "νότια", "νότιας",
    "ανατολική", "ανατολικής", "δυτική", "δυτικής", "κεντρικής",
    # Party and state head nouns.  A capitalised run containing one of these
    # is never an ordinary person's name; the ORG rules own it.
    "κόμμα", "κόμματος", "δημοκρατία", "δημοκρατίας", "δημοκρατική",
    "δημοκρατικής", "ένωση", "ένωσης", "αστυνομία", "αστυνομίας",
    "αυγή", "αυγής", "συμμαχία", "συμμαχίας", "αλλαγή", "αλλαγής",
    "συνασπισμός", "συνασπισμού", "κίνημα", "κινήματος", "ποτάμι",
    "ποταμιού", "κεντρώων", "έλληνες", "ελλήνων", "ανεξάρτητοι",
    "ανεξαρτήτων", "βουλή", "βουλής", "υπουργικό", "υπουργικού",
    "ελληνικής", "ευρωπαϊκής", "διεθνούς", "παγκόσμιας", "λιμενικό",
    "λιμενικού", "πυροσβεστικής", "πολιτική", "πολιτικής", "πολιτικού",
    "προστασία", "προστασίας", "πολίτη", "πολιτών", "βουλευτής",
    "βουλευτή", "βουλευτές", "βουλευτών", "ανεξάρτητος", "ανεξάρτητου",
    "ανεξάρτητοι", "ανεξαρτήτων",
})
def _fold_token(value: str) -> str:
    """Case-fold a token and collapse Greek final sigma for comparisons."""
    return value.casefold().replace("ς", "σ")


#: Greek tonos/diaeresis and final sigma, mapped in one C-level translate
#: call.  The classifier runs this on every Title-Case token in a speech, so
#: it is deliberately cheaper than NFKD decomposition.
_ACCENT_TABLE = str.maketrans(
    "άέήίόύώϊϋΐΰςΆΈΉΊΌΎΏΪΫ",
    "αεηιουωιυιυσΑΕΗΙΟΥΩΙΥ",
)


@lru_cache(maxsize=8192)
def _stem_key(value: str) -> str:
    """Accent-stripped, case-folded token used for O(1) stem lookups.

    Greek parliamentary text inflects heavily; normalising once here lets the
    classifier compare a stem prefix instead of enumerating every ending in
    a regex.
    """
    return str(value).casefold().translate(_ACCENT_TABLE)


#: Institutional head stems.  A Title-Case candidate containing a token that
#: starts with one of these is an ORG.  Keep the stems accent-free and
#: lowercase; unseen inflections are covered without touching a regex.
ORG_HEAD_STEMS = frozenset({
    "υπουργει", "πανεπιστημι", "τραπεζ", "οργανισμ", "ιδρυμ", "εταιρει",
    "συλλογ", "σωματει", "επιτροπ", "αρχη", "υπηρεσι", "μηχανισμ",
    "γραμματει", "περιφερει", "δημο", "κοινοβουλ", "βουλη", "κομματ",
    "δημοκρατ", "ενωσ", "αστυνομ", "αυγη", "συμμαχι", "συνασπισμ",
    "κινημ", "ποταμ", "κεντρων", "ελλην", "ευρωπαικ",
    "διεθν", "παγκοσμι", "λιμεν", "πυροσβεστ", "στρατ", "δικαστηρ",
    "εισαγγελι", "ομοσπονδι", "συνδικαλ", "νοσοκομει", "σχολει",
    "ακαδημι", "ταμει",
})

#: Party-specific stems that are not already covered by an ORG head noun.
PARTY_STEMS = frozenset({
    "συριζ", "πασοκ", "κκε", "ανελ", "συνασπισμ", "κομμουνιστικ",
    "συμπαραταξ", "ποταμ", "κινημ", "σπαρτιατ",
})

#: Party names that need two adjacent stems rather than one generic token.
_PARTY_PAIRS = (
    ("πλευση", "ελευθερι"),
    ("φωνη", "λογικ"),
    ("ανεξαρτητ", "ελλην"),
)

#: Adjectives that may precede an ORG head without breaking the span.
#: Anything else before the head (a place, a role) is emitted separately or
#: dropped, so "Θεσσαλονίκης του Κομμουνιστικού Κόμματος" does not become
#: one organisation name.
_ORG_MODIFIER_STEMS = frozenset({
    "νεα", "νεασ", "ελληνικ", "ευρωπαικ", "ειδικ", "εθνικ", "γενικ",
    "κεντρικ", "διεθν", "παγκοσμι", "δημοκρατικ", "ανεξαρτητ", "λαϊκ",
    "κοινωνικ", "γαλλικ", "γερμανικ", "ιταλικ", "ισπανικ", "βρετανικ",
    "κυβερνητικ", "τοπικ", "περιφερειακ", "δημοτικ", "κοινοτικ",
    "ομοσπονδιακ", "στρατιωτικ", "αστυνομικ", "δικαστικ", "νομοθετικ",
    "ρυθμιστικ", "εποπτικ", "ελεγκτικ", "οικονομικ", "πολιτικ",
    "ανεξαρτητ", "σοσιαλιστικ", "πανελληνι",
})

#: Geographic stems.  A candidate whose tokens all resolve to geography is a
#: LOC; an ORG/party stem always wins first.
GEO_STEMS = frozenset({
    "ελλαδ", "αθην", "θεσσαλονικ", "πατρ", "ηρακλει", "πειραι", "κρητ",
    "κυπρ", "τουρκι", "βουλγαρι", "αλβανι", "μακεδονι", "ευρωπ",
    "μεσογει", "αιγαι", "ιονι", "βρυξελλ", "στρασβουργ", "ουκρανι",
    "ρωσι", "γερμανι", "γαλλι", "ιταλι", "ισπανι", "βορει", "νοτι",
    "ανατολικ", "δυτικ", "κεντρικ", "ευβοια",
})

_CONNECTORS = frozenset({
    "και", "του", "της", "των", "για", "με", "απο", "σε", "στο", "στη",
    "στην", "στον", "στης", "στων",
})

#: Leading determiners are not part of an entity surface.  They are dropped
#: only at the start of a candidate run, so "Υπουργείο Προστασίας του
#: Πολίτη" keeps its internal "του".
_LEADING_ARTICLES = frozenset({
    "ο", "η", "το", "οι", "τα", "τον", "την", "του", "τησ", "των",
    "ενασ", "μια", "ενα",
})


_PER_STOPWORDS = frozenset(_fold_token(item) for item in _PER_STOPWORDS)
_INSTITUTION_WORDS = frozenset(
    _fold_token(item) for item in _INSTITUTION_WORDS)
_PER_STOPWORDS = _PER_STOPWORDS | _INSTITUTION_WORDS

#: Tokens that identify an institution or place, never a person's name.  A
#: generic capitalised sequence containing one of these is left for the
#: ORG/LOC rules instead of being promoted to PER.
_NON_PERSON_WORDS = frozenset(
    _fold_token(token)
    for term in (*_GREEK_ORGS, *_GREEK_LOCS, *_LATIN_ORGS, *_LATIN_LOCS)
    for token in _WORD_RE.findall(term)
) | _PER_STOPWORDS

_GREEK_PERSON = (
    rf"(?P<name>[{_GREEK_CAP}][{_GREEK_LOW}'’\-]+"
    rf"(?:\s+[{_GREEK_CAP}][{_GREEK_LOW}'’\-]+){{1,3}})"
)
_LATIN_PERSON = (
    rf"(?P<name>[{_LATIN_CAP}][{_LATIN_LOW}'’\-]+"
    rf"(?:\s+(?:[{_LATIN_CAP}][{_LATIN_LOW}'’\-]+|of|the|and|de|van|von|der)){{1,3}})"
)
_GREEK_HONORIFIC = re.compile(
    rf"(?:(?:κ\.|κος|κα\.|κυρία|κύριε|κύριος|αξιότιμε|αξιότιμη|συνάδελφε)"
    rf"\s+){_GREEK_PERSON}", re.UNICODE)
_LATIN_HONORIFIC = re.compile(
    rf"(?:(?:Mr\.?|Mrs\.?|Ms\.?|Dr\.?|Prof\.?|President|Commissioner)"
    rf"\s+){_LATIN_PERSON}", re.UNICODE)
_LATIN_GENERIC_PERSON = re.compile(_LATIN_PERSON, re.UNICODE)

#: One lightweight token match per Title-Case word.  Candidate runs are
#: assembled in Python (with a bounded token count) so the classifier can
#: use the shared stem tables instead of a 30-alternative regex.
_GREEK_TITLE_TOKEN = re.compile(
    rf"[{_GREEK_CAP}][{_GREEK_LOW}'’\-]+", re.UNICODE)
_MAX_CANDIDATE_TOKENS = 6
_LATIN_REGION_DYNAMIC = re.compile(
    r"(?P<name>(?:Northern|Southern|Eastern|Western|Central)\s+"
    r"(?:Greece|Europe|Balkans|Macedonia|Aegean|Mediterranean|Italy|"
    r"Africa|Asia|America))")
_GREEK_COMPANY = re.compile(
    rf"(?P<name>[{_GREEK_CAP}][{_GREEK_LOW}'’\-&]+"
    rf"(?:\s+[{_GREEK_CAP}][{_GREEK_LOW}'’\-&]+){{0,3}}\s+"
    rf"(?:Α\.Ε\.|ΑΕ|Ο\.Ε\.|ΟΕ|Ε\.Π\.Ε\.|ΕΠΕ|Ι\.Κ\.Ε\.|ΙΚΕ))", re.UNICODE)
_LATIN_ORG_DYNAMIC = re.compile(
    r"(?P<name>(?:Ministry|University|Bank|Organization|Organisation|Committee|"
    r"Commission|Agency|Institute|Foundation|Council|Court|Tribunal|Department|"
    r"Directorate|Authority)\s+(?:of\s+|for\s+)?(?:[A-Z][A-Za-z'’\-]+\s*){1,5})")
_LATIN_COMPANY = re.compile(
    r"(?P<name>[A-Z][A-Za-z&.\-]+(?:\s+[A-Z][A-Za-z&.\-]+)*\s+"
    r"(?:Inc\.|Ltd\.|LLC|GmbH|PLC|Corp\.|Corporation|Company|Group|Bank))")
_GREEK_LAW = re.compile(
    r"(?P<name>(?:νόμος|νόμου|νόμο|νόμοι|νόμους|νομοσχέδιο|νομοσχεδίου|"
    r"νομοσχέδιον|άρθρο|άρθρου|παράγραφος|παραγράφου|Συνθήκη|Συνθήκης|"
    r"Κανονισμός|Κανονισμού|Οδηγία|Οδηγίας|Απόφαση|Απόφασης)\s+"
    r"(?:υπ'?\s*αριθμ\.?\s*)?\d+(?:/\d+)?(?:/\d{4})?)", re.UNICODE)
_GREEK_LAW_SHORT = re.compile(r"(?P<name>Ν\.\s*\d+/\d{4})", re.UNICODE)
_LATIN_LAW = re.compile(
    r"(?P<name>(?:Article|Regulation|Directive|Decision|Treaty|Act|Bill|Law|"
    r"Amendment)\s+(?:No\.?\s*)?(?:\d+[A-Za-z0-9/.\-]*|\(EU\)\s*\d+/\d+))")
_NUM_CURRENCY = re.compile(
    r"(?P<name>(?:€|\$|£)\s?\d[\d.,]*(?:\s?(?:δισ\.|εκατ\.|million|billion|bn|m))?"
    r"|\d[\d.,]*\s?(?:ευρώ|euro|euros|EUR|USD|GBP|δολάρια|λίρες))", re.UNICODE)
_NUM_PERCENT = re.compile(r"(?P<name>\d[\d.,]*\s?(?:%|‰))", re.UNICODE)
_NUM_DATE = re.compile(
    r"(?P<name>\b\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}\b|"
    r"\b(?:19|20)\d{2}\b)", re.UNICODE)

_REGEX_RULES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("LAW", _GREEK_LAW),
    ("LAW", _GREEK_LAW_SHORT),
    ("LAW", _LATIN_LAW),
    ("LOC", _LATIN_REGION_DYNAMIC),
    ("ORG", _GREEK_COMPANY),
    ("ORG", _LATIN_ORG_DYNAMIC),
    ("ORG", _LATIN_COMPANY),
    ("PER", _GREEK_HONORIFIC),
    ("PER", _LATIN_HONORIFIC),
    ("NUM", _NUM_CURRENCY),
    ("NUM", _NUM_PERCENT),
    ("NUM", _NUM_DATE),
)


def _compile_terms(terms: Iterable[str]) -> re.Pattern[str]:
    ordered = sorted({term.strip() for term in terms if term.strip()},
                     key=len, reverse=True)
    body = "|".join(re.escape(term) for term in ordered)
    return re.compile(rf"(?<![\w])(?P<name>{body})(?![\w])", re.IGNORECASE)


_LEXICON_RULES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("ORG", _compile_terms(_GREEK_ORGS)),
    ("ORG", _compile_terms(_LATIN_ORGS)),
    ("LOC", _compile_terms(_GREEK_LOCS)),
    ("LOC", _compile_terms(_LATIN_LOCS)),
)


# ── optional stanza NER ─────────────────────────────────────────────────────

_STANZA_LOCK = threading.RLock()
_STANZA_PROCESS_LOCK = threading.RLock()
_STANZA_PIPELINES: Dict[str, Any] = {}
_STANZA_UNAVAILABLE: set[str] = set()
#: One load lock per language.  The registry lock is never held while stanza
#: imports torch or downloads a model pack, so extracting Greek cannot wait
#: behind a slow English load (and vice versa).
_STANZA_LOAD_LOCKS: Dict[str, threading.Lock] = {}


def _stanza_enabled() -> bool:
    raw = (os.environ.get("TALOS_STANZA_NER_ENABLED")
           or os.environ.get("TALOS_STANZA_ENABLED"))
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in _FALSY


def _load_stanza_pipeline(language: str) -> Any:
    import stanza

    pipeline = stanza.Pipeline(
        language,
        processors="tokenize,ner",
        use_gpu=False,
        verbose=False,
    )
    # stanza's import pulled torch into the process; apply the budget now.
    apply_torch_threads()
    return pipeline


def _stanza_load_lock(language: str) -> threading.Lock:
    with _STANZA_LOCK:
        lock = _STANZA_LOAD_LOCKS.get(language)
        if lock is None:
            lock = threading.Lock()
            _STANZA_LOAD_LOCKS[language] = lock
        return lock


def _get_stanza_pipeline(language: str) -> Optional[Any]:
    if language not in {"el", "en"}:
        return None
    with _STANZA_LOCK:
        if language in _STANZA_PIPELINES:
            return _STANZA_PIPELINES[language]
        if language in _STANZA_UNAVAILABLE:
            return None
    # Load outside the registry lock: stanza's import and model load can take
    # seconds, and holding the registry lock there would stall every NER
    # extractor in the process.  The per-language lock makes concurrent first
    # requests share one pipeline.
    with _stanza_load_lock(language):
        with _STANZA_LOCK:
            cached = _STANZA_PIPELINES.get(language)
            if cached is not None:
                return cached
            if language in _STANZA_UNAVAILABLE:
                return None
        try:
            pipeline = _load_stanza_pipeline(language)
        except Exception as exc:  # noqa: BLE001 — optional dependency/model
            with _STANZA_LOCK:
                _STANZA_UNAVAILABLE.add(language)
            logger.info("stanza NER %s unavailable (%s); using regex",
                        language, exc)
            return None
        with _STANZA_LOCK:
            _STANZA_PIPELINES[language] = pipeline
        return pipeline


def reset_stanza_ner_pipelines() -> None:
    """Forget cached NER pipelines (tests)."""
    with _STANZA_LOCK:
        _STANZA_PIPELINES.clear()
        _STANZA_UNAVAILABLE.clear()


def _language_for(text: str) -> str:
    greek = len(_GREEK_RE.findall(text))
    letters = len(_WORD_RE.findall(text))
    return "el" if letters and greek / letters >= 0.15 else "en"


def _stanza_spans(text: str, *, use_stanza: bool,
                  warnings: List[str]) -> List[EntitySpan]:
    if not use_stanza or not _stanza_enabled() or not text.strip():
        return []
    language = _language_for(text)
    pipeline = _get_stanza_pipeline(language)
    if pipeline is None:
        warnings.append(
            f"stanza NER ({language}) is unavailable; deterministic "
            "pattern extraction was used for this slice.")
        return []
    try:
        with _STANZA_PROCESS_LOCK:
            document = pipeline(text)
        spans: List[EntitySpan] = []
        for entity in getattr(document, "entities", []) or []:
            label = str(getattr(entity, "type", "") or "").upper()
            if label not in {"PER", "ORG", "LOC"}:
                continue
            start = int(getattr(entity, "start_char", -1))
            end = int(getattr(entity, "end_char", -1))
            if start < 0 or end <= start or end > len(text):
                continue
            start, end = _trim_entity_bounds(text, start, end)
            if end <= start:
                continue
            surface = text[start:end]
            if not surface:
                continue
            spans.append(EntitySpan(
                speech_id="", label=label, text=surface,
                start=start, end=end, source="stanza", confidence=0.9))
        return spans
    except Exception as exc:  # noqa: BLE001 — fallback is deliberate
        logger.warning("stanza NER failed (%s); using regex", exc)
        warnings.append(
            f"stanza NER ({language}) failed; deterministic patterns were "
            "used for this slice.")
        return []


# ── deterministic extraction ────────────────────────────────────────────────


def _span_text(text: str, match: re.Match[str]) -> Tuple[int, int, str]:
    if "name" in match.groupdict() and match.group("name") is not None:
        start, end = match.span("name")
    else:
        start, end = match.span()
    start, end = _trim_entity_bounds(text, start, end)
    return start, end, text[start:end]


def _is_person_candidate(
    surface: str,
    tokens: Optional[Sequence[Tuple[str, int, int, str]]] = None,
) -> bool:
    raw_tokens = (
        [token[0] for token in tokens] if tokens is not None
        else _WORD_RE.findall(surface)
    )
    if not raw_tokens:
        return False
    if _fold_token(raw_tokens[0]) in _HONORIFIC_WORDS:
        # The honourific rule already captures the bare name, and keeping
        # the title in the surface would make "Commissioner Jane Smith" a
        # different table row from every later "Jane Smith".
        return False
    if any(_fold_token(token) in _NON_PERSON_WORDS for token in raw_tokens):
        return False
    tokens = [token for token in raw_tokens
              if _fold_token(token) not in _PER_STOPWORDS]
    if len(tokens) < 2:
        return False
    initials = [token for token in tokens if len(token) == 1]
    return len(initials) < len(tokens)


def _greek_token_stream(text: str) -> List[Tuple[str, int, int, str]]:
    """Tokenize once into ``(surface, start, end, stem)`` tuples."""
    return [
        (match.group(0), match.start(), match.end(),
         _stem_key(match.group(0)))
        for match in _GREEK_TITLE_TOKEN.finditer(text)
    ]


def _greek_candidate_runs(
    text: str,
    tokens: Sequence[Tuple[str, int, int, str]],
) -> List[Tuple[int, int, List[Tuple[str, int, int, str]]]]:
    """Assemble bounded Title-Case runs, allowing only ``_CONNECTORS`` gaps."""
    runs: List[Tuple[int, int, List[Tuple[str, int, int, str]]]] = []
    run: List[Tuple[str, int, int, str]] = []
    run_end = 0

    def flush() -> None:
        nonlocal run
        trimmed = run
        while len(trimmed) > 1 and trimmed[0][3] in _LEADING_ARTICLES:
            trimmed = trimmed[1:]
        if trimmed:
            runs.append((trimmed[0][1], trimmed[-1][2], trimmed))
        run = []

    for token in tokens:
        if run:
            gap = text[run_end:token[1]]
            gap_word = _stem_key(gap.strip()) if gap.strip() else ""
            if gap.strip() and gap_word not in _CONNECTORS:
                flush()
            elif len(run) >= _MAX_CANDIDATE_TOKENS:
                flush()
        run.append(token)
        run_end = token[2]
    flush()
    return runs


_STEM_LENGTHS: Dict[int, FrozenSet[int]] = {}


def _stem_lengths(stems: frozenset[str]) -> FrozenSet[int]:
    cached = _STEM_LENGTHS.get(id(stems))
    if cached is None:
        cached = frozenset(len(stem) for stem in stems)
        _STEM_LENGTHS[id(stems)] = cached
    return cached


def _matches_any_stem(key: str, stems: frozenset[str]) -> bool:
    """Prefix-stem test using set membership, not a per-stem scan."""
    return any(
        key[:length] in stems
        for length in _stem_lengths(stems)
        if length <= len(key)
    )


def _is_geo_key(key: str) -> bool:
    return _matches_any_stem(key, GEO_STEMS)


def _is_party_pair(keys: Sequence[str]) -> bool:
    content = [key for key in keys if key not in _CONNECTORS]
    if len(content) < 2:
        return False
    return any(
        content[index].startswith(first)
        and content[index + 1].startswith(second)
        for index in range(len(content) - 1)
        for first, second in _PARTY_PAIRS
    )


def _candidate_entities(
    text: str,
    run: Sequence[Tuple[str, int, int, str]],
) -> List[Tuple[int, int, str, float]]:
    """Classify one Title-Case run and return zero or more clean spans."""
    keys = [token[3] for token in run]
    content_indices = [
        index for index, key in enumerate(keys) if key not in _CONNECTORS
    ]
    if not content_indices:
        return []
    content = [keys[index] for index in content_indices]
    org_hit = [
        key not in _CONNECTORS
        and (_matches_any_stem(key, ORG_HEAD_STEMS)
             or _matches_any_stem(key, PARTY_STEMS))
        for key in keys
    ]
    geo_hit = [_is_geo_key(key) for key in keys]
    org_start: Optional[int] = None
    party_pair = _is_party_pair(keys)
    for index, key in enumerate(keys):
        if key in _CONNECTORS:
            continue
        if (org_hit[index]
                or (party_pair
                    and any(key.startswith(first)
                            for first, _second in _PARTY_PAIRS))):
            org_start = index
            # Keep an immediately preceding modifier ("Ελληνική",
            # "Ευρωπαϊκή", "Νέας") but drop a location or role prefix.
            while (org_start > 0
                   and _matches_any_stem(
                       keys[org_start - 1], _ORG_MODIFIER_STEMS)):
                org_start -= 1
            break

    if org_start is not None:
        entities: List[Tuple[int, int, str, float]] = []
        prefix = run[:org_start]
        prefix_content = [
            index for index, token in enumerate(prefix)
            if token[3] not in _CONNECTORS
        ]
        if prefix_content and all(geo_hit[index]
                                  for index in prefix_content):
            first, last = prefix_content[0], prefix_content[-1]
            entities.append((
                prefix[first][1], prefix[last][2], "LOC", 0.9))
        org_tokens = run[org_start:]
        if org_tokens:
            entities.append((
                org_tokens[0][1], org_tokens[-1][2], "ORG", 0.9))
        return entities

    surface = text[run[0][1]:run[-1][2]]
    if all(geo_hit[index] for index in content_indices):
        return [(run[0][1], run[-1][2], "LOC", 0.9)]
    if _is_person_candidate(surface, run):
        return [(run[0][1], run[-1][2], "PER", 0.58)]
    return []


def _greek_candidate_spans(text: str) -> List[EntitySpan]:
    spans: List[EntitySpan] = []
    tokens = _greek_token_stream(text)
    for _start, _end, run in _greek_candidate_runs(text, tokens):
        for start, end, label, confidence in _candidate_entities(text, run):
            start, end = _trim_entity_bounds(text, start, end)
            if end <= start:
                continue
            surface = text[start:end]
            spans.append(EntitySpan(
                speech_id="", label=label, text=surface,
                start=start, end=end, source="regex",
                confidence=confidence))
    return spans


def _regex_spans(text: str) -> List[EntitySpan]:
    spans: List[EntitySpan] = []
    for label, pattern in _LEXICON_RULES + _REGEX_RULES:
        for match in pattern.finditer(text):
            start, end, surface = _span_text(text, match)
            if not surface.strip() or end <= start:
                continue
            if label == "PER" and not _is_person_candidate(surface):
                continue
            spans.append(EntitySpan(
                speech_id="", label=label, text=surface.strip(),
                start=start, end=end, source="regex",
                confidence=0.78 if label == "PER" else 0.9))
    # Greek Title-Case runs are tokenized once and classified with the stem
    # tables.  Latin names keep their structural regex.
    spans.extend(_greek_candidate_spans(text))
    for match in _LATIN_GENERIC_PERSON.finditer(text):
        start, end, surface = _span_text(text, match)
        if not _is_person_candidate(surface):
            continue
        spans.append(EntitySpan(
            speech_id="", label="PER", text=surface.strip(),
            start=start, end=end, source="regex", confidence=0.58))
    return spans


def resolve_overlaps(spans: Sequence[EntitySpan]) -> List[EntitySpan]:
    """Keep a deterministic non-overlapping span set.

    Longer spans win at the same start; otherwise label priority breaks the
    tie (LAW > ORG > PER > LOC > NUM), then original ordering.  This prevents
    a generic person match inside an organisation name from producing two
    contradictory annotations.
    """
    ordered = sorted(
        spans,
        key=lambda span: (
            span.start,
            -(span.end - span.start),
            -_LABEL_PRIORITY.get(span.label, 0),
            span.label,
            span.text,
        ),
    )
    kept: List[EntitySpan] = []
    for span in ordered:
        if span.end <= span.start:
            continue
        if any(span.start < other.end and other.start < span.end
               for other in kept):
            continue
        kept.append(span)
    return sorted(kept, key=lambda span: (span.start, span.end))


def extract_entities(
    text: str,
    *,
    speech_id: str = "",
    use_stanza: Optional[bool] = None,
    warnings: Optional[List[str]] = None,
) -> List[EntitySpan]:
    """Extract PER/ORG/LOC/LAW/NUM spans from one text.

    ``use_stanza=None`` follows ``TALOS_STANZA_NER_ENABLED`` (default on).
    A missing model degrades to regex without failing the request.
    """
    warnings = warnings if warnings is not None else []
    text = str(text or "")
    if not text.strip():
        return []
    spans = _stanza_spans(
        text,
        use_stanza=(True if use_stanza is None else bool(use_stanza)),
        warnings=warnings,
    )
    spans.extend(_regex_spans(text))
    for span in spans:
        span.speech_id = speech_id
    return resolve_overlaps(spans)[:_MAX_ENTITIES]


# ── XSS-safe annotation ─────────────────────────────────────────────────────


def _render_query_segment(
    text: str, start: int, end: int,
    ranges: Sequence[Mapping[str, int]],
) -> str:
    """Escape a plain segment and wrap query matches without nesting marks."""
    if start >= end:
        return ""
    clipped = []
    for item in ranges:
        try:
            left = max(start, int(item.get("start", -1)))
            right = min(end, int(item.get("end", -1)))
        except (TypeError, ValueError):
            continue
        if right > left:
            clipped.append((left, right))
    if not clipped:
        return html.escape(text[start:end], quote=False)
    clipped.sort()
    parts: List[str] = []
    cursor = start
    for left, right in clipped:
        if right <= cursor:
            continue
        if left < cursor:
            left = cursor
        if left > cursor:
            parts.append(html.escape(text[cursor:left], quote=False))
        parts.append(
            '<mark class="query-hit">'
            + html.escape(text[left:right], quote=False)
            + '</mark>')
        cursor = right
    if cursor < end:
        parts.append(html.escape(text[cursor:end], quote=False))
    return "".join(parts)


def render_annotated_html(
    text: str,
    spans: Sequence[EntitySpan],
    query_highlights: Optional[Sequence[Mapping[str, int]]] = None,
) -> str:
    """Return escaped speech text with entity and query ``<mark>`` wrappers.

    Every non-mark character goes through :func:`html.escape`; attribute
    values are escaped as well.  A caller may therefore inject this string
    into the DOM without exposing the speech text as markup.  Query marks
    are only rendered in the gaps between entity marks, so the two highlight
    layers never nest or overlap.
    """
    text = str(text or "")
    ranges = list(query_highlights or [])
    ordered = sorted(
        (span for span in spans
         if 0 <= span.start < span.end <= len(text)),
        key=lambda span: (span.start, span.end),
    )
    parts: List[str] = []
    cursor = 0
    for span in ordered:
        if span.start < cursor:
            continue
        if span.start > cursor:
            parts.append(_render_query_segment(
                text, cursor, span.start, ranges))
        label = span.label if span.label in ENTITY_LABELS else "ORG"
        title = _LABEL_TITLE[label]
        parts.append(
            f'<mark class="nlp-entity nlp-entity-{label}" '
            f'data-label="{html.escape(label, quote=True)}" '
            f'data-start="{span.start}" data-end="{span.end}" '
            f'title="{html.escape(title, quote=True)}">'
            f'{html.escape(text[span.start:span.end], quote=False)}</mark>')
        cursor = span.end
    if cursor < len(text):
        parts.append(_render_query_segment(
            text, cursor, len(text), ranges))
    return "".join(parts)


# ── entity table ────────────────────────────────────────────────────────────


def _entity_key(text: str) -> str:
    folded = unicodedata.normalize("NFKC", _SPACE_RE.sub(" ", text.strip()))
    return _fold_token(folded)


def build_entity_table(
    spans: Sequence[EntitySpan],
    *,
    speakers_by_speech: Optional[Mapping[str, str]] = None,
    limit: int = _MAX_ENTITY_ROWS,
) -> List[EntityTableRow]:
    """Aggregate surfaces into the workbench's table rows."""
    speakers_by_speech = speakers_by_speech or {}
    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for span in spans:
        key = (_entity_key(span.text), span.label)
        entry = grouped.setdefault(key, {
            "text": _SPACE_RE.sub(" ", span.text.strip()),
            "label": span.label,
            "count": 0,
            "speech_ids": [],
            "speakers": [],
            "sources": [],
        })
        entry["count"] += 1
        if span.speech_id and span.speech_id not in entry["speech_ids"]:
            entry["speech_ids"].append(span.speech_id)
        speaker = speakers_by_speech.get(span.speech_id, "")
        if speaker and speaker not in entry["speakers"]:
            entry["speakers"].append(speaker)
        if span.source not in entry["sources"]:
            entry["sources"].append(span.source)
    rows = [EntityTableRow(**entry) for entry in grouped.values()]
    rows.sort(key=lambda row: (
        -row.count,
        -_LABEL_PRIORITY.get(row.label, 0),
        row.text.casefold(),
    ))
    return rows[:limit]


# ── persona baseline / stylometry ───────────────────────────────────────────

_STYLE_METRICS = (
    ("mean_sentence_words", "Mean sentence length", "tokens"),
    ("question_rate", "Question rate", "rate"),
    ("exclamation_rate", "Exclamation rate", "rate"),
    ("citation_density", "Citation density", "rate"),
    ("axiom_density", "Axiom density", "rate"),
    ("anecdote_density", "Anecdote density", "rate"),
    ("subordination_density", "Subordination density", "rate"),
    ("emotional_density", "Emotional density", "rate"),
    ("concession_density", "Concession density", "rate"),
    ("confrontation_density", "Confrontation density", "rate"),
    ("conditional_density", "Conditional density", "rate"),
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _library_root(user_id: str) -> Path:
    if user_id:
        try:
            from ..agent.identity import agent_library_dir

            return agent_library_dir(user_id)
        except Exception:  # noqa: BLE001 — fall back to the data layout
            pass
    return _repo_root() / "data" / "users"


def _persona_note(user_id: str, agent_id: str) -> Optional[Path]:
    if not agent_id:
        return None
    candidate = _library_root(user_id) / agent_id / "agent.md"
    if candidate.is_file():
        return candidate
    root = _repo_root() / "data" / "users"
    if root.is_dir():
        for note in root.glob(f"*/agents/{agent_id}/agent.md"):
            if note.is_file():
                return note
    return None


def resolve_agent_for_speaker(
    speaker_name: str, *, user_id: str = "",
) -> str:
    """Resolve a speech's speaker label to a persona card id when possible."""
    name = str(speaker_name or "").strip()
    if not name:
        return ""
    try:
        from .europarl_client import normalize_agent_id

        candidate = normalize_agent_id(name)
        if candidate and _persona_note(user_id, candidate):
            return candidate
    except Exception:  # noqa: BLE001 — best-effort resolution
        pass
    root = _repo_root() / "data" / "users"
    if not root.is_dir():
        return ""
    target = _entity_key(name)
    for note in root.glob("*/agents/*/agent.md"):
        try:
            metadata = frontmatter.load(note).metadata or {}
        except Exception:  # noqa: BLE001 — a broken card is not fatal
            continue
        if _entity_key(str(
                metadata.get("display_name") or metadata.get("title")
                or "")) == target:
            return str(metadata.get("agent_id") or note.parent.name)
    return ""


def load_persona_baseline(
    agent_id: str, *, user_id: str = "",
) -> Dict[str, Any]:
    """Read a persona card's mined metrics and display name."""
    note = _persona_note(user_id, agent_id)
    if note is None:
        return {}
    try:
        metadata = frontmatter.load(note).metadata or {}
    except Exception:  # noqa: BLE001 — legacy/broken card
        return {}
    provenance = metadata.get("mining_provenance") or {}
    metrics = provenance.get("metrics") or {}
    if not metrics:
        metrics = ((provenance.get("train") or {}).get("metrics") or {})
    result = {
        "agent_id": str(metadata.get("agent_id") or agent_id),
        # Prefer the canonical source-script title.  Curated cards often keep
        # an English ``display_name`` while fallback/EP cards carry only a
        # Greek ``title``; choosing the title uniformly keeps one bundle from
        # mixing scripts for the same speaker set.
        "display_name": str(
            metadata.get("title") or metadata.get("display_name")
            or agent_id),
        "metrics": {
            str(key): float(value)
            for key, value in dict(metrics).items()
            if isinstance(value, (int, float))
        },
        "style_vector": metadata.get("style_vector") or {},
        "source_author_id": str(metadata.get("source_author_id") or ""),
        "source_author_ids": [
            str(item) for item in (metadata.get("source_author_ids") or [])
            if str(item).strip()
        ],
        "ep_person_id": str(metadata.get("ep_person_id") or ""),
    }
    return result


def _english_metrics_for(text: str) -> Tuple[Optional[EnglishStyleMetrics], List[str]]:
    warnings: List[str] = []
    letters = len(_WORD_RE.findall(text))
    greek = len(_GREEK_RE.findall(text))
    if letters < 30 or (greek / letters) > 0.08:
        return None, warnings
    try:
        metrics = compute_english_style_metrics(text, use_stanza=False)
        return metrics, warnings
    except Exception as exc:  # noqa: BLE001 — optional measurement
        warnings.append(f"English lexical diversity skipped: {exc}")
        return None, warnings


def _greek_metrics_for(text: str) -> Tuple[Optional[EnglishStyleMetrics], List[str]]:
    warnings: List[str] = []
    words = _WORD_RE.findall(text)
    if len(words) < 30:
        return None, warnings
    greek_words = sum(1 for word in words if _GREEK_RE.search(word))
    if greek_words / len(words) < 0.5:
        return None, warnings
    try:
        metrics = compute_greek_style_metrics(text)
        return metrics, warnings
    except Exception as exc:  # noqa: BLE001 — optional measurement
        warnings.append(f"Greek lexical diversity skipped: {exc}")
        return None, warnings


def _build_stylometry(
    groups: Mapping[str, Dict[str, Any]],
    *,
    user_id: str,
    baselines: Dict[str, Dict[str, Any]],
    warnings: List[str],
) -> List[StylometryTableRow]:
    rows: List[StylometryTableRow] = []
    computed: Dict[str, StyleMetrics] = {}
    for key, group in groups.items():
        text = "\n\n".join(group["texts"]).strip()
        if not text:
            continue
        computed[key] = compute_style_metrics(
            key, [{"text": text, "metadata": {}}])
    if not computed:
        return rows

    for metric, label, unit in _STYLE_METRICS:
        values: List[StylometryCell] = []
        for key, metrics in computed.items():
            group = groups[key]
            agent_id = str(group.get("agent_id") or "")
            baseline = (baselines.get(agent_id) or {}).get("metrics", {})
            raw = getattr(metrics, metric, None)
            if raw is None:
                continue
            value = float(raw)
            base = baseline.get(metric)
            base_value = float(base) if isinstance(base, (int, float)) else None
            values.append(StylometryCell(
                speaker_id=agent_id or key,
                display_name=str(group.get("display_name") or key),
                value=round(value, 4),
                baseline=(round(base_value, 4) if base_value is not None else None),
                delta=(round(value - base_value, 4)
                       if base_value is not None else None),
                baseline_scope=("persona" if base_value is not None
                                else "none"),
            ))
        if values:
            rows.append(StylometryTableRow(
                metric=metric, label=label, unit=unit,
                engine="deterministic", values=values))

    # English-only slices gain lemma diversity and subordination; a Greek
    # slice does not, so the table never implies a cross-language baseline.
    english: Dict[str, EnglishStyleMetrics] = {}
    for key, group in groups.items():
        text = "\n\n".join(group["texts"]).strip()
        metrics, extra = _english_metrics_for(text)
        warnings.extend(extra)
        if metrics is not None:
            english[key] = metrics
    if english:
        for metric, label, unit in (
            ("lemma_ttr", "Lemma type-token ratio", "rate"),
            ("lemma_mtld", "Lemma MTLD", "score"),
            ("subordination_rate", "Subordination rate", "rate"),
        ):
            values = []
            for key, metrics in english.items():
                group = groups[key]
                raw = getattr(metrics, metric, None)
                if raw is None:
                    continue
                values.append(StylometryCell(
                    speaker_id=str(group.get("agent_id") or key),
                    display_name=str(group.get("display_name") or key),
                    value=round(float(raw), 4),
                ))
            if values:
                rows.append(StylometryTableRow(
                    metric=metric, label=label, unit=unit,
                    engine="english-regex", values=values))

    # Greek slices gain Greek stanza lemmas, dependency syntax and
    # subordination.  A mixed or English slice never enters this block, so
    # the table does not imply a cross-language baseline.
    greek: Dict[str, EnglishStyleMetrics] = {}
    for key, group in groups.items():
        text = "\n\n".join(group["texts"]).strip()
        metrics, extra = _greek_metrics_for(text)
        warnings.extend(extra)
        if metrics is not None:
            greek[key] = metrics
    if greek:
        engine = next(iter(greek.values())).engine
        for metric, label, unit in (
            ("lemma_ttr", "Lemma type-token ratio", "rate"),
            ("lemma_mtld", "Lemma MTLD", "score"),
            ("subordination_rate", "Subordination rate", "rate"),
            ("mean_dependency_depth", "Mean dependency depth", "depth"),
        ):
            values = []
            for key, metrics in greek.items():
                group = groups[key]
                raw = getattr(metrics, metric, None)
                if raw is None:
                    continue
                values.append(StylometryCell(
                    speaker_id=str(group.get("agent_id") or key),
                    display_name=str(group.get("display_name") or key),
                    value=round(float(raw), 4),
                ))
            if values:
                rows.append(StylometryTableRow(
                    metric=metric, label=label, unit=unit,
                    engine=engine, values=values))
    return rows


# ── bundle assembly ─────────────────────────────────────────────────────────


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_SPEAKER_SUFFIX_RE = re.compile(
    r",\s*(?:εξ\s+ονόματος(?:\s+της\s+ομάδας)?|on\s+behalf\s+of"
    r"(?:\s+the\s+group)?|για\s+την\s+ομάδα).*$",
    re.IGNORECASE | re.UNICODE)


def clean_speaker_name(value: str) -> str:
    """Drop the EP "on behalf of the group" suffix from a speaker label."""
    return _SPACE_RE.sub(
        " ", _SPEAKER_SUFFIX_RE.sub("", str(value or ""))).strip(" ,;")


def _coerce_item(item: Mapping[str, Any]) -> Dict[str, Any]:
    text = str(item.get("text") or "")
    speech_id = str(item.get("speech_id") or "")
    speaker_name = clean_speaker_name(
        str(item.get("speaker_name") or "Unknown speaker")) or "Unknown speaker"
    speaker_id = str(item.get("speaker_id") or "")
    return {
        "speech_id": speech_id,
        "speaker_id": speaker_id,
        "speaker_name": speaker_name,
        "session_date": str(item.get("session_date") or ""),
        "session_title": str(item.get("session_title") or ""),
        "text": text,
        "metadata": dict(item.get("metadata") or {}),
        "agent_id": str(item.get("agent_id") or ""),
    }


def _persist_nlp_bundle(bundle: NlpAnalysisBundle, *, started: float) -> None:
    """Record one deterministic NER/stylometry run; never fail the analysis."""
    try:
        from ..telemetry import log_rag_nlp

        log_rag_nlp("nlp_analysis", {
            "scope": bundle.scope,
            "query": (bundle.query or "")[:200],
            "agent_ids": list(bundle.agent_ids or []),
            "speech_count": int(bundle.speech_count or 0),
            "entity_count": len(bundle.entities or []),
            "stylometry_rows": len(bundle.stylometry or []),
            "engine": bundle.engine,
            "ok": bool(bundle.ok),
            "error": bundle.error or "",
            "warnings": len(bundle.warnings or []),
            "elapsed_ms": round(
                (time.perf_counter() - started) * 1000, 1),
        })
    except Exception:  # noqa: BLE001 — telemetry must not break analysis
        logger.debug("could not persist NLP telemetry", exc_info=True)


def analyse_items(
    items: Sequence[Mapping[str, Any]],
    *,
    scope: str,
    query: str = "",
    user_id: str = "",
    agent_ids: Optional[Sequence[str]] = None,
    use_stanza: Optional[bool] = None,
) -> NlpAnalysisBundle:
    """Analyse an arbitrary set of speech/slice items into one bundle."""
    started = time.perf_counter()
    warnings: List[str] = []
    coerced = [_coerce_item(item) for item in items]
    coerced = [item for item in coerced if item["text"].strip()]
    if not coerced:
        bundle = NlpAnalysisBundle(
            ok=False,
            error="No speech text was available for this analysis.",
            scope=scope, query=query,
            agent_ids=list(agent_ids or []),
            generated_at=_now(), warnings=warnings,
        )
        _persist_nlp_bundle(bundle, started=started)
        return bundle

    explicit_agents = [str(agent) for agent in (agent_ids or []) if agent]
    baselines: Dict[str, Dict[str, Any]] = {}
    for agent_id in explicit_agents:
        baseline = load_persona_baseline(agent_id, user_id=user_id)
        if baseline:
            baselines[agent_id] = baseline

    for item in coerced:
        if not item["agent_id"]:
            resolved = resolve_agent_for_speaker(
                item["speaker_name"], user_id=user_id)
            if resolved:
                item["agent_id"] = resolved
        agent_id = item["agent_id"]
        if agent_id and agent_id not in baselines:
            baseline = load_persona_baseline(agent_id, user_id=user_id)
            if baseline:
                baselines[agent_id] = baseline
        if agent_id and not item["session_title"]:
            item["session_title"] = str(
                item["metadata"].get("debate_title")
                or item["metadata"].get("session_title") or "")

    all_spans: List[EntitySpan] = []
    annotated: List[AnnotatedSpeech] = []
    groups: Dict[str, Dict[str, Any]] = {}
    speakers_by_speech: Dict[str, str] = {}
    any_stanza = False
    total_text = 0
    for item in coerced[:_MAX_SPEECHES]:
        text = item["text"]
        if len(text) > _MAX_TEXT_CHARS:
            text = text[:_MAX_TEXT_CHARS]
            warnings.append(
                f"Speech {item['speech_id']} was truncated to "
                f"{_MAX_TEXT_CHARS:,} characters for annotation.")
        if total_text + len(text) > _MAX_BUNDLE_TEXT_CHARS:
            warnings.append(
                "The bundle text cap was reached; later speeches were "
                "omitted from the annotated view.")
            break
        total_text += len(text)
        item_spans = extract_entities(
            text, speech_id=item["speech_id"],
            use_stanza=use_stanza, warnings=warnings)
        any_stanza = any_stanza or any(s.source == "stanza" for s in item_spans)
        all_spans.extend(item_spans)
        speakers_by_speech[item["speech_id"]] = item["speaker_name"]
        annotated.append(AnnotatedSpeech(
            speech_id=item["speech_id"],
            speaker_id=item["speaker_id"],
            speaker_name=item["speaker_name"],
            session_date=item["session_date"],
            session_title=item["session_title"],
            text=text,
            html=render_annotated_html(text, item_spans),
            char_count=len(text),
        ))
        group_key = item["agent_id"] or item["speaker_id"] \
            or item["speaker_name"]
        group = groups.setdefault(group_key, {
            "texts": [],
            "display_name": item["speaker_name"],
            "agent_id": item["agent_id"],
        })
        group["texts"].append(text)
        if item["agent_id"] and group["agent_id"] != item["agent_id"]:
            group["agent_id"] = item["agent_id"]

    # Prefer the persona card's display name when one was resolved.
    for key, group in groups.items():
        agent_id = group.get("agent_id") or ""
        if agent_id and baselines.get(agent_id, {}).get("display_name"):
            group["display_name"] = baselines[agent_id]["display_name"]
        elif not group.get("display_name"):
            group["display_name"] = key

    stylometry = _build_stylometry(
        groups, user_id=user_id, baselines=baselines, warnings=warnings)
    entity_table = build_entity_table(
        all_spans, speakers_by_speech=speakers_by_speech)
    resolved_agents = list(dict.fromkeys(
        explicit_agents + [
            item["agent_id"] for item in coerced if item["agent_id"]
        ]))
    bundle = NlpAnalysisBundle(
        ok=True,
        scope=scope,
        query=query,
        agent_ids=resolved_agents,
        speech_count=len(annotated),
        speech_ids=[item.speech_id for item in annotated],
        entity_table=entity_table,
        stylometry=stylometry,
        annotated_speeches=annotated,
        entities=all_spans[:_MAX_ENTITIES],
        engine="stanza+regex" if any_stanza else "regex",
        warnings=list(dict.fromkeys(warnings))[:12],
        generated_at=_now(),
    )
    _persist_nlp_bundle(bundle, started=started)
    return bundle


# ── catalog / retrieval adapters ────────────────────────────────────────────

def _catalog_items(
    speech_ids: Sequence[str],
    *,
    agent_id: str = "",
    catalog: Any = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    from ..search.catalog import CorpusCatalog, SearchIndexError

    warnings: List[str] = []
    items: List[Dict[str, Any]] = []
    ids = [str(item).strip() for item in speech_ids if str(item).strip()]
    ids = list(dict.fromkeys(ids))[:_MAX_SPEECHES]
    owns_catalog = catalog is None
    try:
        active = catalog or CorpusCatalog()
        if owns_catalog:
            active.__enter__()
        try:
            for speech_id in ids:
                lookup = speech_id[:-5] if speech_id.endswith("-full") else speech_id
                try:
                    speech = active.full_speech(lookup)
                except SearchIndexError as exc:
                    warnings.append(f"{speech_id}: {exc}")
                    continue
                if not speech:
                    warnings.append(
                        f"{speech_id}: not found in the Screen-2 catalogue.")
                    continue
                rows = speech.get("chunks") or []
                metadata = dict(rows[0]) if rows else {}
                text = str(speech.get("full_text") or "").strip()
                if not text:
                    warnings.append(f"{speech_id}: the full text is empty.")
                    continue
                items.append({
                    "speech_id": speech_id,
                    "speaker_id": str(metadata.get("speaker_id") or ""),
                    "speaker_name": clean_speaker_name(
                        str(metadata.get("speaker_name")
                            or "Unknown speaker")) or "Unknown speaker",
                    "session_date": str(
                        metadata.get("session_date")
                        or metadata.get("sitting_date") or ""),
                    "session_title": str(
                        metadata.get("session_title")
                        or metadata.get("topic") or ""),
                    "text": text,
                    "metadata": metadata,
                    "agent_id": agent_id,
                })
        finally:
            if owns_catalog:
                active.__exit__(None, None, None)
    except SearchIndexError as exc:
        return [], [str(exc)]
    return items, warnings


def inspect_speech_nlp(
    speech_ids: Sequence[str],
    *,
    user_id: str = "",
    project_id: str = "",
    agent_id: str = "",
    catalog: Any = None,
    use_stanza: Optional[bool] = None,
) -> NlpAnalysisBundle:
    """Structured NER/stylometry for explicit Screen-2 speech ids."""
    if not speech_ids:
        return NlpAnalysisBundle(
            ok=False, error="Provide at least one speech id.",
            generated_at=_now())
    items, warnings = _catalog_items(
        speech_ids, agent_id=agent_id, catalog=catalog)
    if not items:
        return NlpAnalysisBundle(
            ok=False,
            error=("No speech could be loaded from the Screen-2 catalogue. "
                   "Check the speech ids and rebuild the index if needed."),
            scope="speech",
            agent_ids=[agent_id] if agent_id else [],
            warnings=warnings,
            generated_at=_now(),
        )
    bundle = analyse_items(
        items, scope="speech", user_id=user_id,
        agent_ids=[agent_id] if agent_id else [],
        use_stanza=use_stanza)
    bundle.warnings = list(dict.fromkeys(warnings + bundle.warnings))[:12]
    return bundle


def _retrieval_items(
    agent_id: str,
    query: str,
    *,
    user_id: str,
    top_k: int,
) -> Tuple[List[Dict[str, Any]], str, List[str]]:
    from ..rag.service import search_memory

    warnings: List[str] = []
    baseline = load_persona_baseline(agent_id, user_id=user_id)
    display_name = str(
        baseline.get("display_name") or agent_id)
    try:
        context = search_memory(
            user_id=user_id,
            agent_id=agent_id,
            query=query,
            top_k=max(1, min(int(top_k), _MAX_RETRIEVED_PER_AGENT)),
        )
    except Exception as exc:  # noqa: BLE001 — reported as a warning
        return [], display_name, [f"{agent_id}: retrieval failed: {exc}"]
    if not context.chunks:
        return [], display_name, [
            f"{agent_id}: no memory chunks matched “{query}”."]
    items: List[Dict[str, Any]] = []
    for chunk in context.chunks:
        metadata = dict(chunk.metadata or {})
        items.append({
            "speech_id": chunk.chunk_id,
            "speaker_id": agent_id,
            "speaker_name": display_name,
            "session_date": str(
                metadata.get("sitting_date")
                or metadata.get("session_date") or ""),
            "session_title": str(
                metadata.get("debate_title")
                or metadata.get("session_title")
                or chunk.topic or ""),
            "text": chunk.text,
            "metadata": metadata,
            "agent_id": agent_id,
        })
    return items, display_name, warnings


def analyze_query_slice_nlp(
    agent_id: str,
    query: str,
    *,
    user_id: str = "",
    project_id: str = "",
    top_k: int = 8,
    use_stanza: Optional[bool] = None,
) -> NlpAnalysisBundle:
    """Retrieve one persona's topic slice and analyse it."""
    agent_id = str(agent_id or "").strip()
    query = str(query or "").strip()
    if not agent_id or not query:
        return NlpAnalysisBundle(
            ok=False,
            error="Both agent_id and query are required.",
            scope="query", query=query,
            generated_at=_now())
    items, display_name, warnings = _retrieval_items(
        agent_id, query, user_id=user_id, top_k=top_k)
    if not items:
        return NlpAnalysisBundle(
            ok=False,
            error=(f"No retrievable memory for {display_name} on this topic. "
                   "Ingest the speaker's record first, or broaden the query."),
            scope="query", query=query, agent_ids=[agent_id],
            warnings=warnings, generated_at=_now())
    bundle = analyse_items(
        items, scope="query", query=query, user_id=user_id,
        agent_ids=[agent_id], use_stanza=use_stanza)
    bundle.warnings = list(dict.fromkeys(warnings + bundle.warnings))[:12]
    return bundle


def compare_speakers_nlp(
    agent_ids: Sequence[str],
    topic_query: str,
    *,
    user_id: str = "",
    project_id: str = "",
    top_k: int = 6,
    use_stanza: Optional[bool] = None,
) -> NlpAnalysisBundle:
    """Analyse the same topic slice for two or more speakers."""
    requested = [str(agent).strip() for agent in agent_ids if str(agent).strip()]
    requested = list(dict.fromkeys(requested))[:6]
    topic_query = str(topic_query or "").strip()
    if len(requested) < 2 or not topic_query:
        return NlpAnalysisBundle(
            ok=False,
            error="Provide at least two speaker agent ids and a topic query.",
            scope="compare", query=topic_query,
            agent_ids=requested, generated_at=_now())
    items: List[Dict[str, Any]] = []
    warnings: List[str] = []
    for agent_id in requested:
        agent_items, _display, agent_warnings = _retrieval_items(
            agent_id, topic_query, user_id=user_id, top_k=top_k)
        items.extend(agent_items)
        warnings.extend(agent_warnings)
    if not items:
        return NlpAnalysisBundle(
            ok=False,
            error="No speaker returned retrievable memory for this topic.",
            scope="compare", query=topic_query, agent_ids=requested,
            warnings=warnings, generated_at=_now())
    bundle = analyse_items(
        items, scope="compare", query=topic_query, user_id=user_id,
        agent_ids=requested, use_stanza=use_stanza)
    bundle.warnings = list(dict.fromkeys(warnings + bundle.warnings))[:12]
    return bundle


# ── compact tool-facing summary ─────────────────────────────────────────────


def bundle_summary(bundle: NlpAnalysisBundle, limit: int = 11_000) -> str:
    """Compact JSON for an agent tool result, with entity/stylometry rows."""
    payload: Dict[str, Any] = {
        "ok": bundle.ok,
        "scope": bundle.scope,
        "query": bundle.query,
        "agent_ids": bundle.agent_ids,
        "speech_count": bundle.speech_count,
        "speech_ids": bundle.speech_ids,
        "engine": bundle.engine,
        "entity_table": [row.model_dump() for row in bundle.entity_table[:30]],
        "stylometry": [row.model_dump() for row in bundle.stylometry[:12]],
        "warnings": bundle.warnings,
        "generated_at": bundle.generated_at,
    }
    if not bundle.ok:
        payload["error"] = bundle.error
    while len(json.dumps(payload, ensure_ascii=False,
                         separators=(",", ":"))) > limit \
            and len(payload["entity_table"]) > 5:
        payload["entity_table"].pop()
        payload["truncated"] = True
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
