"""Corpus-grounded politician personas.

The corpus exposes 1,700+ person-typed speaker names. This package builds a
canonical roster (merging spelling variants and dropping role labels), packs
the evidence for one politician, and authors the agent note the studio loads.
"""

from .roster import (  # noqa: F401
    ARTIFACT_WORDS,
    RosterEntry,
    build_roster,
    fold_name,
    make_agent_id,
    transliterate,
    write_roster,
)
