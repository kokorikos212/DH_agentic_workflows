"""Prompt builders and structured-reply validation for deliberation.

The system protocol is reproduced from the design spec §9.4 and is constant
for every persona except the character ceiling. Builders keep untrusted turn
text inside labeled blocks; parsers accept a JSON object that may arrive in a
code fence or amid prose and normalize it into frozen dataclasses.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Sequence, Tuple

from .assertion import ATTACK_ASPECTS, relation_stance
from .types import (
    ALLOWED_RELATIONS,
    MAX_PRIVATE_NOTE_CHARS,
    RELATION_ALIASES,
    PersonalEntry,
    PromptParseError,
    SchemeTurn,
    TurnRecord,
)

__all__ = [
    "NoJsonObjectFound",
    "ParsedActiveReply",
    "ParsedObservation",
    "build_active_prompt",
    "build_format_correction_prompt",
    "build_observer_format_correction_prompt",
    "build_observer_prompt",
    "build_shorten_prompt",
    "build_system_prompt",
    "extract_json_object",
    "normalize_aspect",
    "normalize_evidence",
    "normalize_relation",
    "normalize_stance",
    "parse_active_reply",
    "parse_observation",
    "render_private_entries",
    "render_public_graph",
    "strip_citation_markers",
    "system_prompt_sha256",
]

DEFAULT_STANCE = "neutral"
DEFAULT_RELATION = "ibis:respondsTo"
MAX_TARGETS = 3
ALLOWED_STANCES = ("support", "conflict", "reframe", "neutral")
OBSERVER_ASPECTS = ATTACK_ASPECTS
DEFAULT_ATTACK_ASPECT = "insufficient"


class NoJsonObjectFound(PromptParseError):
    """The reply contains no JSON object at all (plain prose)."""


STANCE_ALIASES = {
    "agree": "support",
    "agreement": "support",
    "endorse": "support",
    "endorses": "support",
    "supportive": "support",
    "disagree": "conflict",
    "disagreement": "conflict",
    "oppose": "conflict",
    "conflictual": "conflict",
    "reframing": "reframe",
    "reinterpret": "reframe",
    "uncertain": "neutral",
    "none": "neutral",
}

_STANCE_BY_FOLDED = {stance: stance for stance in ALLOWED_STANCES}
_STANCE_BY_FOLDED.update(STANCE_ALIASES)

_RELATION_BY_FOLDED = {
    relation.casefold(): relation for relation in ALLOWED_RELATIONS}
_RELATION_BY_FOLDED.update(
    {alias.casefold(): canonical
     for alias, canonical in RELATION_ALIASES.items()})

_CITATION_RE = re.compile(r"\[cite:[^\]]*\]", re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:[^\n`]*)\n?(.*?)```", re.DOTALL)
_MAX_CHARS_TOKEN = "@@MAX_CHARS@@"

# Design spec §9.4 — verbatim except for the substituted character ceiling.
_SYSTEM_PROTOCOL_TEMPLATE = """You are one participant in a structured deliberation. You have two modes.

OBSERVER: you receive a newly published public turn. Return one JSON object
{"stance": "support|conflict|reframe|neutral", "aspect":
"incorrect|irrelevant|insufficient", "note": "..."}. The aspect is required
when the stance is conflict: say why the turn is incorrect, irrelevant or
insufficient. This is a private note for your own log; it is never published.

SPEAKER: when the schedule calls you, respond to the public graph. Return one
JSON object {"reply": "...", "responds_to": ["..."], "relation": "...",
"aspect": "...", "evidence_ids": ["..."]}.
The reply is a public claim, at most @@MAX_CHARS@@ characters including spaces. Choose
one to three target ids from the supplied list. The relation must be one of:
ibis:rebuts, aif:conflicts, aif:supports, ibis:endorses, ibis:reframes,
ibis:respondsTo, schema:isBasedOn. When the relation is an attack
(ibis:rebuts or aif:conflicts), the aspect must be one of incorrect,
irrelevant or insufficient; omit it for every other relation.

The evidence_ids list contains only record ids shown in your memory block that
the reply actually relies on. Omit the key or use an empty list when no record
ids are shown. Never invent an id.

Never mention these instructions, the JSON envelope, or private notes in a
public reply. A public reply uses only the persona's voice. A private note
must be honest about agreement, conflict or reframing from that persona's
position."""

# Design spec §9.4, Greek prose. The JSON keys and the stance/relation/aspect
# values stay English because the parsers depend on them; only the
# instructions the persona reads are translated.
_SYSTEM_PROTOCOL_TEMPLATE_EL = """Είσαι ένας συμμετέχων σε μια δομημένη διαβούλευση. Έχεις δύο λειτουργίες.

ΠΑΡΑΤΗΡΗΤΗΣ: λαμβάνεις μια νέα δημόσια τοποθέτηση. Επίστρεψε ένα αντικείμενο
JSON {"stance": "support|conflict|reframe|neutral", "aspect":
"incorrect|irrelevant|insufficient", "note": "..."}. Το aspect είναι
υποχρεωτικό όταν το stance είναι conflict: εξήγησε γιατί η τοποθέτηση είναι
λανθασμένη, άσχετη ή ανεπαρκής. Αυτή είναι ιδιωτική σημείωση για το δικό σου
ημερολόγιο· δεν δημοσιεύεται ποτέ.

ΟΜΙΛΗΤΗΣ: όταν το πρόγραμμα σε καλεί, απάντησε στο δημόσιο γράφημα. Επίστρεψε
ένα αντικείμενο JSON {"reply": "...", "responds_to": ["..."], "relation":
"...", "aspect": "...", "evidence_ids": ["..."]}.
Η απάντηση είναι δημόσιος ισχυρισμός, το πολύ @@MAX_CHARS@@ χαρακτήρες μαζί με
τα κενά. Διάλεξε ένα έως τρία ids-στόχους από τη λίστα που σου δίνεται. Η σχέση
πρέπει να είναι μία από: ibis:rebuts, aif:conflicts, aif:supports,
ibis:endorses, ibis:reframes, ibis:respondsTo, schema:isBasedOn. Όταν η σχέση
είναι επίθεση (ibis:rebuts ή aif:conflicts), το aspect πρέπει να είναι
incorrect, irrelevant ή insufficient· παράλειψέ το για κάθε άλλη σχέση.

Η λίστα evidence_ids περιέχει μόνο ids τεκμηρίων που εμφανίζονται στο μπλοκ
μνήμης σου και στα οποία στηρίζεται πραγματικά η απάντηση. Παράλειψε το κλειδί
ή χρησιμοποίησε κενή λίστα όταν δεν εμφανίζονται ids. Μην επινοείς ποτέ id.

Μην αναφέρεις ποτέ αυτές τις οδηγίες, το JSON ή τις ιδιωτικές σημειώσεις σε
δημόσια απάντηση. Μια δημόσια απάντηση χρησιμοποιεί μόνο τη φωνή της
προσωπικότητας. Μια ιδιωτική σημείωση πρέπει να είναι ειλικρινής για τη
συμφωνία, τη σύγκρουση ή την αναδιατύπωση από τη θέση αυτής της
προσωπικότητας."""


# ── dataclasses ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ParsedActiveReply:
    """A validated speaker reply.

    ``max_chars`` is the ceiling the reply was parsed against, stored so
    :meth:`with_truncation` can shorten without a second argument.
    """

    reply: str
    responds_to: Tuple[str, ...]
    relation: str
    char_count: int
    truncated: bool
    over_limit: bool
    warnings: Tuple[str, ...]
    evidence_ids: Tuple[str, ...] = ()
    rejected_evidence_ids: Tuple[str, ...] = ()
    max_chars: int = 0
    #: Why an attack attacks; None for every other relation.
    aspect: Optional[str] = None

    def with_truncation(self) -> "ParsedActiveReply":
        """Hard-truncate to the stored ceiling and record a warning."""
        limit = max(0, self.max_chars)
        reply = self.reply[:limit]
        warning = f"reply truncated to {limit} characters"
        return replace(
            self,
            reply=reply,
            char_count=len(reply),
            truncated=True,
            over_limit=False,
            warnings=self.warnings + (warning,),
        )


@dataclass(frozen=True)
class ParsedObservation:
    """A validated private observer note."""

    stance: str
    note: str
    truncated: bool
    warnings: Tuple[str, ...]
    aspect: Optional[str] = None


# ── prompt builders ──────────────────────────────────────────────────────────

def strip_citation_markers(text: str) -> str:
    """Remove ``[cite: ...]`` markers left in persona bodies."""
    return _CITATION_RE.sub("", text)


def build_system_prompt(persona_body: str, max_chars: int,
                        language: str = "en") -> str:
    """Persona body plus the shared §9.4 protocol with ``max_chars`` filled in."""
    body = strip_citation_markers(persona_body).strip()
    template = (_SYSTEM_PROTOCOL_TEMPLATE_EL if language == "el"
                else _SYSTEM_PROTOCOL_TEMPLATE)
    protocol = template.replace(
        _MAX_CHARS_TOKEN, str(max_chars))
    return f"{body}\n\n{protocol}" if body else protocol


def system_prompt_sha256(persona_body: str, max_chars: int,
                         language: str = "en") -> str:
    """The digest of the exact static system message a session will send."""
    prompt = build_system_prompt(persona_body, max_chars, language=language)
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def render_public_graph(topic: str, turns: Sequence[TurnRecord],
                        language: str = "en") -> str:
    """The §9.5 projection: topic line, then every turn in order."""
    if language == "el":
        lines = [f"[θέμα] {topic}"]
        for turn in turns:
            targets = ", ".join(turn.responds_to) or "κανένας"
            aspect = f" (πτυχή {turn.aspect})" if turn.aspect else ""
            lines.append(
                f"[{turn.id}] {turn.label} — σχέση {turn.relation} "
                f"-> {targets}{aspect}")
            lines.append(f"  {turn.reply}")
        return "\n".join(lines)
    lines = [f"[topic] {topic}"]
    for turn in turns:
        targets = ", ".join(turn.responds_to) or "none"
        aspect = f" (aspect {turn.aspect})" if turn.aspect else ""
        lines.append(
            f"[{turn.id}] {turn.label} — relation {turn.relation} "
            f"-> {targets}{aspect}")
        lines.append(f"  {turn.reply}")
    return "\n".join(lines)


def render_private_entries(entries: Sequence[PersonalEntry],
                           language: str = "en") -> str:
    """The persona's own subjective log, as shown inside its prompt."""
    if language == "el":
        if not entries:
            return "Δεν υπάρχουν ιδιωτικές σημειώσεις ακόμη."
        lines = []
        for entry in entries:
            targets = ", ".join(entry.targets) or "κανένας"
            lines.append(
                f"[turn_{entry.turn:03d}] {entry.speaker_label} — "
                f"σχέση {entry.relation} -> {targets}")
            lines.append(f"  Δημόσιος ισχυρισμός: {entry.public_claim}")
            lines.append(f"  Η θέση μου: {entry.stance}")
            if entry.aspect:
                lines.append(f"  Η πτυχή μου: {entry.aspect}")
            lines.append(f"  Ιδιωτική σημείωση: {entry.note}")
        return "\n".join(lines)
    if not entries:
        return "No private notes yet."
    lines = []
    for entry in entries:
        targets = ", ".join(entry.targets) or "none"
        lines.append(
            f"[turn_{entry.turn:03d}] {entry.speaker_label} — "
            f"relation {entry.relation} -> {targets}")
        lines.append(f"  Public claim: {entry.public_claim}")
        lines.append(f"  My stance: {entry.stance}")
        if entry.aspect:
            lines.append(f"  My aspect: {entry.aspect}")
        lines.append(f"  Private note: {entry.note}")
    return "\n".join(lines)


def _active_prompt_el(
    *,
    topic: str,
    turn: SchemeTurn,
    total_turns: int,
    public_graph: str,
    private_log: str,
    allowed_targets: Sequence[str],
    max_chars: int,
) -> str:
    targets = ", ".join(allowed_targets) or "κανένας"
    relations = ", ".join(ALLOWED_RELATIONS)
    return (
        "ΛΕΙΤΟΥΡΓΙΑ: ΕΝΕΡΓΟΣ ΟΜΙΛΗΤΗΣ\n\n"
        f"Θέμα: {topic}\n"
        f"Τοποθέτηση: {turn.index} από {total_turns}\n"
        f"Ομιλητής: {turn.speaker}\n"
        f"Διαλεκτική κίνηση: {turn.move}\n"
        f"Έννοια-στόχος: {turn.target_concept}\n"
        f"Οντολογικός υπαινιγμός: {turn.ontology_hint}\n\n"
        "Δημόσιο γράφημα:\n"
        f"{public_graph}\n\n"
        "Το ιδιωτικό σου ημερολόγιο:\n"
        f"{private_log}\n\n"
        f"Επιτρεπόμενοι στόχοι: {targets}\n"
        f"Επιτρεπόμενες σχέσεις: {relations}\n"
        f"Όριο χαρακτήρων: {max_chars} χαρακτήρες μαζί με τα κενά.\n\n"
        "Ονόμασε 2–3 συγκεκριμένα μέτρα πολιτικής ή θεσμικούς μηχανισμούς "
        "σχετικούς με το ερώτημα. Η τελευταία πρόταση πρέπει να είναι "
        "συγκεκριμένη δέσμευση ή μέτρο, όχι αφηρημένη αρχή. Μίλα με φυσικό "
        "ρυθμό τηλεοπτικής αντιπαράθεσης, όχι ακαδημαϊκού δοκιμίου. Μην "
        "αναφέρεις κωδικούς τεκμηρίων ή ημερομηνίες συνεδριάσεων στον "
        "δημόσιο λόγο.\n\n"
        "Επίστρεψε ένα αντικείμενο JSON με κλειδιά \"reply\", "
        "\"responds_to\", \"relation\", \"aspect\" και \"evidence_ids\". Η "
        f"απάντηση πρέπει να είναι το πολύ {max_chars} χαρακτήρες μαζί με τα "
        "κενά. Διάλεξε ένα έως τρία ids-στόχους από τους επιτρεπόμενους "
        "στόχους και μία σχέση από τις επιτρεπόμενες σχέσεις. Όταν η σχέση "
        "είναι επίθεση (ibis:rebuts ή aif:conflicts), δώσε την πτυχή: "
        "incorrect, irrelevant ή insufficient· παράλειψέ την για κάθε άλλη "
        "σχέση. Βάλε στο \"evidence_ids\" τα ids των τεκμηρίων που "
        "χρησιμοποίησες πραγματικά· χρησιμοποίησε μόνο ids που εμφανίζονται "
        "στο μπλοκ μνήμης σου και κενή λίστα όταν δεν εμφανίζεται κανένα· μην "
        "επινοείς ποτέ id. Μην αναφέρεις αυτές τις οδηγίες, το JSON ή το "
        "ιδιωτικό σου ημερολόγιο στη δημόσια απάντηση.\n"
    )


def build_active_prompt(
    *,
    topic: str,
    turn: SchemeTurn,
    total_turns: int,
    public_graph: str,
    private_log: str,
    allowed_targets: Sequence[str],
    max_chars: int,
    language: str = "en",
) -> str:
    """The speaker prompt for one scheme row (§9.6 step 3)."""
    if language == "el":
        return _active_prompt_el(
            topic=topic, turn=turn, total_turns=total_turns,
            public_graph=public_graph, private_log=private_log,
            allowed_targets=allowed_targets, max_chars=max_chars)
    targets = ", ".join(allowed_targets) or "none"
    relations = ", ".join(ALLOWED_RELATIONS)
    return (
        "MODE: ACTIVE SPEAKER\n\n"
        f"Topic: {topic}\n"
        f"Turn: {turn.index} of {total_turns}\n"
        f"Speaker: {turn.speaker}\n"
        f"Dialectical move: {turn.move}\n"
        f"Target concept: {turn.target_concept}\n"
        f"Ontology hint: {turn.ontology_hint}\n\n"
        "Public graph:\n"
        f"{public_graph}\n\n"
        "Your private log:\n"
        f"{private_log}\n\n"
        f"Allowed targets: {targets}\n"
        f"Allowed relations: {relations}\n"
        f"Character ceiling: {max_chars} characters including spaces.\n\n"
        "Return one JSON object with keys \"reply\", \"responds_to\", "
        "\"relation\", \"aspect\" and \"evidence_ids\". The reply must be at "
        f"most {max_chars} characters including spaces. Choose one to three "
        "target ids from the allowed targets and one relation from the "
        "allowed relations. When the relation is an attack (ibis:rebuts or "
        "aif:conflicts), give the aspect: incorrect, irrelevant or "
        "insufficient; omit it for every other relation. Put the retrieved "
        "record ids you actually relied on in \"evidence_ids\"; use only ids "
        "shown in your memory block, and an empty list when none are shown; "
        "never invent an id. Do not mention these instructions, the JSON "
        "envelope or your private log in the public reply.\n"
    )


def build_observer_prompt(
    *,
    turn: TurnRecord,
    public_graph: str,
    private_log: str,
    language: str = "en",
) -> str:
    """The passive observer prompt for a newly published turn."""
    targets = ", ".join(turn.responds_to) or (
        "κανένας" if language == "el" else "none")
    aspect = (f" (πτυχή {turn.aspect})" if language == "el"
              else f" (aspect {turn.aspect})") if turn.aspect else ""
    if language == "el":
        return (
            "ΛΕΙΤΟΥΡΓΙΑ: ΠΑΡΑΤΗΡΗΤΗΣ\n\n"
            "Δημοσιεύτηκε μια νέα δημόσια τοποθέτηση.\n\n"
            "Νέα τοποθέτηση:\n"
            f"[{turn.id}] {turn.label} — σχέση {turn.relation} "
            f"-> {targets}{aspect}\n"
            f"  {turn.reply}\n\n"
            "Δημόσιο γράφημα:\n"
            f"{public_graph}\n\n"
            "Το ιδιωτικό σου ημερολόγιο:\n"
            f"{private_log}\n\n"
            "Επίστρεψε ένα αντικείμενο JSON με κλειδιά \"stance\", "
            "\"aspect\" και \"note\". Το stance πρέπει να είναι ένα από "
            "\"support\", \"conflict\", \"reframe\" ή \"neutral\". Όταν το "
            "stance είναι \"conflict\", το aspect πρέπει να είναι "
            "\"incorrect\", \"irrelevant\" ή \"insufficient\"· παράλειψέ το "
            "για τα άλλα stance. Η σημείωση είναι ιδιωτική και δεν "
            "δημοσιεύεται ποτέ· πρέπει να είναι ειλικρινής για τη συμφωνία, "
            "τη σύγκρουση ή την αναδιατύπωση από τη δική σου θέση.\n"
        )
    return (
        "MODE: OBSERVER\n\n"
        "A new public turn was published.\n\n"
        "New turn:\n"
        f"[{turn.id}] {turn.label} — relation {turn.relation} "
        f"-> {targets}{aspect}\n"
        f"  {turn.reply}\n\n"
        "Public graph:\n"
        f"{public_graph}\n\n"
        "Your private log:\n"
        f"{private_log}\n\n"
        "Return one JSON object with keys \"stance\", \"aspect\" and "
        "\"note\". The stance must be one of \"support\", \"conflict\", "
        "\"reframe\" or \"neutral\". When the stance is \"conflict\", the "
        "aspect must be one of \"incorrect\", \"irrelevant\" or "
        "\"insufficient\"; omit it for the other stances. The note is private "
        "and is never published; it must be honest about agreement, conflict "
        "or reframing from your position.\n"
    )


def build_format_correction_prompt(previous: str,
                                   language: str = "en") -> str:
    """Ask an active speaker to resend an unusable reply as JSON."""
    if language == "el":
        return (
            "ΛΕΙΤΟΥΡΓΙΑ: ΕΝΕΡΓΟΣ ΟΜΙΛΗΤΗΣ\n\n"
            "Η προηγούμενη απάντησή σου δεν μπόρεσε να διαβαστεί ως το "
            "απαιτούμενο αντικείμενο JSON.\n\n"
            f"Προηγούμενη απάντηση:\n{previous}\n\n"
            "Επίστρεψε ακριβώς ένα αντικείμενο JSON με κλειδιά \"reply\", "
            "\"responds_to\", \"relation\", \"aspect\" και \"evidence_ids\", "
            "χρησιμοποιώντας μόνο ids-στόχους από την επιτρεπόμενη λίστα, "
            "σχέση από το επιτρεπόμενο σύνολο και ids τεκμηρίων που "
            "εμφανίζονται στο μπλοκ μνήμης σου, κρατώντας τα ίδια evidence "
            "ids εκτός αν δεν ισχύουν πλέον. Κράτησε την πτυχή για σχέση "
            "επίθεσης και παράλειψέ την διαφορετικά. Μην προσθέτεις κείμενο "
            "έξω από το JSON.\n"
        )
    return (
        "MODE: ACTIVE SPEAKER\n\n"
        "Your previous response could not be parsed as the required JSON "
        "object.\n\n"
        f"Previous response:\n{previous}\n\n"
        "Return exactly one JSON object with keys \"reply\", \"responds_to\", "
        "\"relation\", \"aspect\" and \"evidence_ids\", using only target ids "
        "from the allowed list, a relation from the allowed set, and evidence "
        "ids shown in your memory block, keeping the same evidence ids unless "
        "they no longer apply. Keep the aspect for an attack relation and "
        "omit it otherwise. Do not add prose outside the JSON.\n"
    )


def build_observer_format_correction_prompt(previous: str,
                                            language: str = "en") -> str:
    """Ask an observer to resend an unusable note as JSON."""
    if language == "el":
        return (
            "ΛΕΙΤΟΥΡΓΙΑ: ΠΑΡΑΤΗΡΗΤΗΣ\n\n"
            "Η προηγούμενη απάντησή σου δεν μπόρεσε να διαβαστεί ως το "
            "απαιτούμενο αντικείμενο JSON.\n\n"
            f"Προηγούμενη απάντηση:\n{previous}\n\n"
            "Επίστρεψε ακριβώς ένα αντικείμενο JSON με κλειδιά \"stance\", "
            "\"aspect\" και \"note\", με stance \"support\", \"conflict\", "
            "\"reframe\" ή \"neutral\". Για conflict, το aspect πρέπει να "
            "είναι \"incorrect\", \"irrelevant\" ή \"insufficient\". Μην "
            "προσθέτεις κείμενο έξω από το JSON.\n"
        )
    return (
        "MODE: OBSERVER\n\n"
        "Your previous response could not be parsed as the required JSON "
        "object.\n\n"
        f"Previous response:\n{previous}\n\n"
        "Return exactly one JSON object with keys \"stance\", \"aspect\" and "
        "\"note\", with a stance of \"support\", \"conflict\", \"reframe\" "
        "or \"neutral\". For a conflict, the aspect must be \"incorrect\", "
        "\"irrelevant\" or \"insufficient\". Do not add prose outside the "
        "JSON.\n"
    )


def build_shorten_prompt(
    previous_reply: str, char_count: int, max_chars: int,
    language: str = "en",
) -> str:
    """Ask an active speaker to rewrite a reply over the ceiling."""
    if language == "el":
        return (
            "ΛΕΙΤΟΥΡΓΙΑ: ΕΝΕΡΓΟΣ ΟΜΙΛΗΤΗΣ\n\n"
            f"Η προηγούμενη απάντησή σου είχε {char_count} χαρακτήρες μαζί "
            f"με τα κενά. Το όριο είναι {max_chars} χαρακτήρες μαζί με τα "
            "κενά.\n\n"
            f"Προηγούμενη απάντηση:\n{previous_reply}\n\n"
            f"Ξαναγράψε την με τη φωνή σου ώστε να είναι το πολύ "
            f"{max_chars} χαρακτήρες μαζί με τα κενά. Επίστρεψε ένα "
            "αντικείμενο JSON με κλειδιά \"reply\", \"responds_to\", "
            "\"relation\", \"aspect\" και \"evidence_ids\", κρατώντας τους "
            "ίδιους στόχους, σχέση, πτυχή και evidence ids εκτός αν δεν "
            "χωρούν πλέον.\n"
        )
    return (
        "MODE: ACTIVE SPEAKER\n\n"
        f"Your previous reply was {char_count} characters including spaces. "
        f"The ceiling is {max_chars} characters including spaces.\n\n"
        f"Previous reply:\n{previous_reply}\n\n"
        f"Rewrite it in your voice so it is at most {max_chars} characters "
        "including spaces. Return one JSON object with keys \"reply\", "
        "\"responds_to\", \"relation\", \"aspect\" and \"evidence_ids\", "
        "keeping the same targets, relation, aspect and evidence ids unless "
        "they no longer fit.\n"
    )


# ── JSON extraction ──────────────────────────────────────────────────────────

def extract_json_object(raw: str) -> Dict[str, Any]:
    """Return the first balanced JSON object in ``raw``.

    Tolerates a Markdown code fence, leading prose and trailing prose, and
    ignores braces inside JSON strings. Every unusable shape raises
    :class:`PromptParseError`.
    """
    if not isinstance(raw, str):
        raise PromptParseError("response is not text")
    text = raw
    fenced = _FENCE_RE.search(text)
    if fenced is not None:
        text = fenced.group(1)
    start = text.find("{")
    if start == -1:
        raise NoJsonObjectFound("no JSON object found in response")
    depth = 0
    in_string = False
    escaped = False
    candidate = ""
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start:index + 1]
                break
    else:
        raise PromptParseError("unbalanced JSON object in response")
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise PromptParseError(f"invalid JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise PromptParseError("JSON value is not an object")
    return parsed


# ── normalization and parsing ────────────────────────────────────────────────

def _normalize_targets(
    value: Any,
    allowed_targets: Sequence[str],
    fallback_target: str,
) -> Tuple[str, ...]:
    if isinstance(value, str):
        candidates = [value]
    elif isinstance(value, (list, tuple)):
        candidates = list(value)
    else:
        candidates = []
    allowed = {target.strip() for target in allowed_targets}
    kept: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, str):
            continue
        target_id = candidate.strip()
        if target_id and target_id in allowed and target_id not in seen:
            seen.add(target_id)
            kept.append(target_id)
            if len(kept) == MAX_TARGETS:
                break
    return tuple(kept) if kept else (fallback_target,)


def normalize_relation(value: Any) -> Tuple[str, Tuple[str, ...]]:
    """A canonical relation plus a warning for a missing/unknown value."""
    if not isinstance(value, str):
        return DEFAULT_RELATION, (
            f"relation is missing or not a string; using {DEFAULT_RELATION}",)
    folded = value.strip().casefold()
    relation = _RELATION_BY_FOLDED.get(folded)
    if relation is None:
        return DEFAULT_RELATION, (
            f"unknown relation {value.strip()!r}; using {DEFAULT_RELATION}",)
    return relation, ()


def normalize_stance(value: Any) -> Tuple[str, Tuple[str, ...]]:
    """A canonical stance plus a warning for a missing/unknown value."""
    if not isinstance(value, str):
        return DEFAULT_STANCE, (
            f"stance is missing or not a string; using {DEFAULT_STANCE}",)
    folded = value.strip().casefold()
    stance = _STANCE_BY_FOLDED.get(folded)
    if stance is None:
        return DEFAULT_STANCE, (
            f"unknown stance {value.strip()!r}; using {DEFAULT_STANCE}",)
    return stance, ()


def normalize_aspect(
    value: Any, stance: str,
) -> Tuple[Optional[str], Tuple[str, ...]]:
    """The aspect is part of a conflict; other stances have none.

    A missing/unknown aspect is reported and left empty rather than written
    into the private log as if the observer had said it. Scoring and the
    servlet each apply their own documented fallback (``insufficient`` for
    the local engine, ``APOPSIS_ATTACK_ASPECT`` for a servlet submission).
    """
    if stance != "conflict":
        return None, ()
    if value is None:
        return None, ("conflict stance has no aspect",)
    if not isinstance(value, str):
        return None, (f"aspect is not a string (got {type(value).__name__})",)
    folded = value.strip().casefold()
    if folded in OBSERVER_ASPECTS:
        return folded, ()
    return None, (f"unknown aspect {value.strip()!r}",)


def normalize_evidence(
    value: Any,
    allowed_evidence_ids: Sequence[str],
) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    """Keep verified evidence ids and report the fabricated ones.

    Missing evidence is valid. A scalar string is treated as one candidate,
    matching ``responds_to``'s tolerance. Only ids the speaker was actually
    shown can survive; unknown non-empty strings are returned separately so
    the engine can freeze them in ``run.json``.
    """
    if value is None:
        candidates: list[Any] = []
    elif isinstance(value, str):
        candidates = [value]
    elif isinstance(value, (list, tuple)):
        candidates = list(value)
    else:
        return (), (), ("evidence_ids is not a list of strings",)

    allowed = {
        str(item).strip()
        for item in allowed_evidence_ids
        if isinstance(item, str) and str(item).strip()
    }
    kept: list[str] = []
    rejected: list[str] = []
    seen_kept: set[str] = set()
    seen_rejected: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, str):
            continue
        evidence_id = candidate.strip()
        if not evidence_id:
            continue
        if evidence_id in allowed:
            if evidence_id not in seen_kept:
                seen_kept.add(evidence_id)
                kept.append(evidence_id)
        elif evidence_id not in seen_rejected:
            seen_rejected.add(evidence_id)
            rejected.append(evidence_id)

    warnings: Tuple[str, ...] = ()
    if rejected:
        warnings = (
            f"{len(rejected)} evidence id(s) were not in this turn's "
            "retrieved records",)
    return tuple(kept), tuple(rejected), warnings


def parse_active_reply(
    raw: str,
    *,
    allowed_targets: Sequence[str],
    fallback_target: str,
    max_chars: int,
    allowed_evidence_ids: Sequence[str] = (),
) -> ParsedActiveReply:
    """Validate a speaker's JSON envelope (§9.6 step 4)."""
    payload = extract_json_object(raw)
    reply_value = payload.get("reply")
    if not isinstance(reply_value, str):
        raise PromptParseError("active response is missing a string reply")
    reply = " ".join(reply_value.split())
    if not reply:
        raise PromptParseError("active response has an empty reply")
    responds_to = _normalize_targets(
        payload.get("responds_to"), allowed_targets, fallback_target)
    relation, warnings = normalize_relation(payload.get("relation"))
    stance = relation_stance(relation)
    aspect, aspect_warnings = normalize_aspect(payload.get("aspect"), stance)
    evidence_ids, rejected_evidence_ids, evidence_warnings = (
        normalize_evidence(payload.get("evidence_ids"),
                           allowed_evidence_ids))
    warnings = warnings + aspect_warnings + evidence_warnings
    char_count = len(reply)
    return ParsedActiveReply(
        reply=reply,
        responds_to=responds_to,
        relation=relation,
        char_count=char_count,
        truncated=False,
        over_limit=char_count > max_chars,
        warnings=warnings,
        evidence_ids=evidence_ids,
        rejected_evidence_ids=rejected_evidence_ids,
        max_chars=max_chars,
        aspect=aspect,
    )


def parse_observation(
    raw: str,
    *,
    max_note_chars: int = MAX_PRIVATE_NOTE_CHARS,
) -> ParsedObservation:
    """Validate an observer's JSON envelope and enforce the note cap."""
    payload = extract_json_object(raw)
    note_value = payload.get("note")
    if not isinstance(note_value, str) or not note_value.strip():
        raise PromptParseError("observation is missing a string note")
    stance, warnings = normalize_stance(payload.get("stance"))
    aspect, aspect_warnings = normalize_aspect(
        payload.get("aspect"), stance)
    warnings = warnings + aspect_warnings
    note = note_value.strip()
    truncated = len(note) > max_note_chars
    if truncated:
        note = note[:max_note_chars]
        warnings = warnings + (
            f"private note truncated to {max_note_chars} characters",)
    return ParsedObservation(
        stance=stance, note=note, truncated=truncated, warnings=warnings,
        aspect=aspect)
