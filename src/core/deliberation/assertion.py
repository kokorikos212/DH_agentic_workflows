"""The argumentation assertion vocabulary shared by every agent surface.

An assertion commits a public claim to the IBIS/AIF argumentation framework:
the claim carries a relation to its target and, when it attacks, the aspect in
which the target is attacked. The Apopsis bridge compiles exactly these
fields into its Position/Argument/Vote graph, so an agent's structural choice
is what the s-mDiCE scorer evaluates.

The module is vocabulary only: it has no JSON parsing and no transport. The
deliberation prompts and the network receiver parser both import it, which
keeps the relation spellings from drifting apart.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

__all__ = [
    "ASSERTION_SCHEMA",
    "ATTACK_ASPECTS",
    "ATTACK_RELATIONS",
    "RELATION_ARGUMENT_MAPPING",
    "RELATION_STANCE",
    "STANCE_TO_VOTE",
    "relation_argument_mapping",
    "relation_stance",
]

#: Version written beside a parsed reaction, so a run can be re-read later.
ASSERTION_SCHEMA = "talos-assertion-v1"

#: The APOPSIS aspect instantiation: why an attack rejects its target.
ATTACK_ASPECTS: Tuple[str, str, str] = (
    "incorrect", "irrelevant", "insufficient")

#: Relations that assert an attack; only these carry an aspect.
ATTACK_RELATIONS = frozenset({"ibis:rebuts", "aif:conflicts"})

#: Canonical relation -> the stance it expresses toward the target.
RELATION_STANCE: Dict[str, str] = {
    "aif:supports": "support",
    "ibis:endorses": "support",
    "schema:isBasedOn": "support",
    "ibis:rebuts": "conflict",
    "aif:conflicts": "conflict",
    "ibis:reframes": "reframe",
    "ibis:respondsTo": "neutral",
}

#: Canonical relation -> Apopsis argument mapping and optional annotation.
RELATION_ARGUMENT_MAPPING: Dict[str, Tuple[str, Optional[str]]] = {
    "aif:supports": ("supports", None),
    "ibis:endorses": ("supports", None),
    "schema:isBasedOn": ("supports", None),
    "ibis:rebuts": ("objectsTo", None),
    "aif:conflicts": ("objectsTo", None),
    "ibis:respondsTo": ("respondsTo", None),
    "ibis:reframes": ("respondsTo", "reframe"),
}

#: A stance -> an Apopsis vote. ``reframe`` is an annotation, never a vote.
STANCE_TO_VOTE: Dict[str, str] = {
    "support": "accept",
    "conflict": "reject",
    "neutral": "abstain",
}


def relation_stance(relation: str) -> str:
    """The stance ``relation`` expresses; unknown relations answer neutrally."""
    return RELATION_STANCE.get(str(relation), "neutral")


def relation_argument_mapping(relation: str) -> Tuple[str, Optional[str]]:
    """The Apopsis ``(mapping, annotation)`` for ``relation``.

    An unknown relation degrades to a neutral ``respondsTo`` argument rather
    than inventing support or an attack.
    """
    return RELATION_ARGUMENT_MAPPING.get(str(relation), ("respondsTo", None))
