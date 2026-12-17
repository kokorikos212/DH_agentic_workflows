"""Concept expansion for the corpus search bar.

A single mixed embedding or a raw keyword query is not enough for Greek
parliamentary prose. The examples that matter here are concrete:

* ``σεξ`` occurs inside ``προσέξτε`` as a substring;
* ``προσφυγ*`` covers both ``πρόσφυγες`` (refugees) and ``προσφυγή``
  (a legal appeal).

The first phase therefore uses curated concept vocabularies and FTS tokens,
not substring matching. Every expansion is visible to the client so the
search result can explain what it looked for, and the UI lets the user
remove or edit a concept before re-running the query.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

from .text import fold_text, token_prefixes

logger = logging.getLogger(__name__)
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_EXPANSION_CACHE: Dict[str, Tuple[str, ...]] = {}
_EXPANSION_LOCK = threading.Lock()


@dataclass(frozen=True)
class Concept:
    """One user-visible topic and the tokens that implement it."""

    id: str
    label: str
    terms: Tuple[str, ...]
    query_terms: Tuple[str, ...]


def _slug(label: str) -> str:
    slug = _SLUG_RE.sub("-", fold_text(label).strip()).strip("-")
    return slug[:64] or "topic"


def _concept(label: str, terms: Sequence[str]) -> Concept:
    normalised = tuple(
        fold_text(term).strip() for term in terms if fold_text(term).strip())
    query_terms = tuple(
        term if term.endswith("*") else f"{term}*" for term in normalised)
    return Concept(
        id=_slug(label),
        label=label.strip().title() if label.isascii() else label.strip(),
        terms=normalised,
        query_terms=query_terms,
    )


#: Curated multilingual vocabularies. The Greek forms are deliberately
#: prefix expressions: they match the inflected parliamentary surface forms
#: without turning into substring matches.
_LEXICON: Dict[str, Concept] = {}


def _register(label: str, aliases: Iterable[str],
              terms: Sequence[str]) -> None:
    concept = _concept(label, terms)
    for alias in {label, *aliases}:
        _LEXICON[fold_text(alias).strip()] = concept


_register(
    "Sex",
    ("sexuality", "sexual", "sexism", "sexual orientation",
     "σεξ", "σεξουαλικότητα", "σεξουαλικός", "σεξισμός"),
    (
        "σεξ", "σεξουαλ", "σεξισμ", "γενετησ", "αφροδισ",
        "λοατκι", "ομοφυλοφιλ",
    ),
)
_register(
    "Gender",
    ("gender identity", "φύλο", "έμφυλο", "εμφυλο"),
    ("εμφυλ", "φυλο", "ταυτοτητα φυλου"),
)
_register(
    "Immigration",
    ("migration", "migrant", "migrants", "immigrant", "immigrants",
     "refugee", "refugees", "asylum", "μετανάστευση", "μεταναστευση",
     "μεταναστευτικό", "μετανάστες", "μεταναστες", "πρόσφυγες",
     "προσφυγες", "άσυλο", "ασυλο"),
    (
        "μεταναστ", "μεταναστευτ", "λαθρομεταναστ", "αλλοδαπ",
        "προσφυγ", "ασυλ", "ιθαγενει", "δουβλιν", "φροντεξ",
    ),
)
_register(
    "Refugees",
    ("refugee", "refugees", "asylum seekers", "asylum"),
    ("προσφυγ", "ασυλ", "προσφυγικ", "αιτων ασυλο"),
)
_register(
    "Violence",
    ("violence", "violent", "abuse", "domestic violence", "βία",
     "βιαιοπραγία", "κακοποίηση"),
    ("βια", "βιαιοπραγ", "βιασμ", "κακοποιησ", "ενδοοικογενει"),
)
_register(
    "Labour",
    ("labor", "employment", "workers", "working conditions"),
    ("εργαζομεν", "εργασια", "απασχολησ", "ανεργι", "μισθ", "συμβασ"),
)
_register(
    "Economy",
    ("economic", "growth", "budget", "fiscal"),
    ("οικονομι", "οικονομικ", "αναπτυξ", "προϋπολογισμ", "δημοσιονομ"),
)
_register(
    "Education",
    ("schools", "universities", "students"),
    ("εκπαιδευ", "σχολει", "πανεπιστημι", "φοιτητ", "μαθητ"),
)
_register(
    "Health",
    ("healthcare", "hospitals", "patients"),
    ("υγεια", "υγειονομ", "νοσοκομει", "ασθεν", "ιατρ"),
)
_register(
    "Climate",
    ("environment", "climate change", "energy"),
    ("κλιμα", "περιβαλλον", "ενεργει", "ανανεωσιμ"),
)
_register(
    "Housing",
    ("rent", "housing crisis"),
    ("στεγασ", "ενοικι", "κατοικι", "ακινητ"),
)


def _llm_greek_terms(label: str, user_id: str = "") -> Tuple[str, ...]:
    """Optional Greek expansion for an arbitrary English topic.

    Curated concepts are handled without a model. For a new English topic,
    ask the deployment's chat model for a short Greek parliamentary
    vocabulary. The result is cached; a missing key, unreachable endpoint or
    malformed answer falls back to the generic token path.
    """
    if os.environ.get("TALOS_SEARCH_LLM_EXPAND", "1").strip().lower() in {
            "0", "false", "off", "no"}:
        return ()
    raw = str(label or "").strip()
    if not raw or not re.search(r"[A-Za-z]", raw) \
            or re.search(r"[Α-Ωα-ω]", raw):
        return ()
    key = fold_text(raw)
    with _EXPANSION_LOCK:
        cached = _EXPANSION_CACHE.get(key)
    if cached is not None:
        return cached
    terms: Tuple[str, ...] = ()
    try:
        from src.llm import build_chat_client, resolve_llm_target

        target = resolve_llm_target(user_id)
        if not target.configured:
            raise RuntimeError(f"{target.key_label} is not configured")
        client = build_chat_client(target, timeout=6.0, max_retries=0)
        completion = client.chat.completions.create(
            model=target.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You expand a research topic into Greek search "
                        "vocabulary for Hellenic Parliament plenary "
                        "transcripts. Return ONLY a JSON array of 5-10 short "
                        "Greek keywords or phrases, without explanations."),
                },
                {"role": "user", "content": raw},
            ],
            temperature=0,
            max_tokens=180,
            # A tiny JSON keyword list must not spend its budget on the
            # endpoint's default-on chain-of-thought.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        content = completion.choices[0].message.content or ""
        start = content.find("[")
        end = content.rfind("]")
        if start >= 0 and end > start:
            payload = json.loads(content[start:end + 1])
        else:
            payload = re.split(r"[,;\n]+", content)
        if isinstance(payload, list):
            terms = tuple(
                str(item).strip() for item in payload
                if str(item).strip())[:10]
    except Exception as exc:  # noqa: BLE001 — search must still work
        logger.debug("[search] LLM query expansion unavailable for %r: %s",
                     raw, exc)
        terms = ()
    with _EXPANSION_LOCK:
        _EXPANSION_CACHE[key] = terms
    return terms


def is_curated_label(label: str) -> bool:
    """True when a multi-word label is a curated phrase, not loose terms."""
    return fold_text(label).strip() in _LEXICON


def concept_for(label: str, *, user_id: str = "",
                expand_llm: bool = True) -> Concept:
    """Return the curated concept or a generic token concept."""
    raw = str(label or "").strip()
    folded = fold_text(raw).strip()
    curated = _LEXICON.get(folded)
    if curated is not None:
        return curated
    # Generic fallback: tokenise the query and use prefix expressions. This
    # is safe for Greek, though it cannot bridge arbitrary English synonyms;
    # curated concepts and the optional LLM expansion cover those.
    terms = token_prefixes(raw, minimum=3, maximum_tokens=8)
    if expand_llm:
        llm_terms = _llm_greek_terms(raw, user_id)
        if llm_terms:
            terms = list(llm_terms)
    if not terms:
        terms = [folded] if folded else []
    return _concept(raw or "Topic", terms)


def resolve_concepts(labels: Sequence[str], query: str = "", *,
                     user_id: str = "") -> List[Concept]:
    """Resolve the UI's concept labels, falling back to the raw query.

    Labels are kept distinct by id; the same concept twice in a query only
    contributes once. A client that sends a whole conjunction phrase as one
    label still gets separate concepts because the conjunction separators
    are split here as well as in the browser.
    """
    raw_labels: List[str] = []
    for label in labels:
        for part in re.split(
                r"\s+(?:and|or|και|ή)\s+|[,;]+",
                str(label), flags=re.IGNORECASE):
            part = part.strip()
            if part:
                raw_labels.append(part)
    if not raw_labels and str(query).strip():
        raw_labels = [str(query).strip()]
    seen = set()
    resolved: List[Concept] = []
    for label in raw_labels:
        concept = concept_for(label, user_id=user_id)
        if not concept.terms or concept.id in seen:
            continue
        seen.add(concept.id)
        resolved.append(concept)
    return resolved


def fts_expression(concept: Concept) -> str:
    """The OR expression for one concept inside an FTS5 MATCH."""
    terms = []
    for term in concept.query_terms:
        raw = str(term).strip()
        prefix = raw.endswith("*")
        body = raw[:-1] if prefix else raw
        words = [
            re.sub(r"[^\w]+", "", part, flags=re.UNICODE)
            for part in body.split()
        ]
        words = [part for part in words if part]
        if not words:
            continue
        if len(words) == 1:
            terms.append(f"{words[0]}*" if prefix else words[0])
        else:
            phrase = " ".join(words)
            terms.append(f'"{phrase}"*' if prefix else f'"{phrase}"')
    return " OR ".join(terms)
