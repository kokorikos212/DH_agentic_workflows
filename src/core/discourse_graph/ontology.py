"""Canonical ontology for the Talos discourse graph.

Every URI the studio writes, reads or normalizes is declared here exactly
once, so the rest of ``discourse_graph`` never spells an IRI inline.

The vocabulary
--------------
The graph is an **IBIS** argumentation structure (Issues, Positions) whose
nodes are also typed as **AIF** I-nodes so the argumentation can be exported
to standard interchange tooling. On top of that:

* ``skos:Concept`` — the topics a claim is about, so hub centrality is a
  graph property rather than a keyword count.
* ``schema:Person`` / ``prov:Activity`` — who asserted what, and which
  reified speech act carried it.
* ``ex:`` — the studio's own terms (``ex:justificationWeight``,
  ``ex:SpeechAct``, ``ex:durationSeconds``) that the metrics in
  :mod:`~talos_src.core.discourse_graph.sparql` aggregate over.

Namespace URIs are load-bearing
-------------------------------
These strings are **not** interchangeable with their plausible variants. The
LLM writes TTL against them, the SPARQL presets match on them, the React
canvas maps edge types through them, and Digital_Humanities' analytics
resolve them. ``http://www.arg.tech/aif#`` is the one this project has always
used for AIF (not ``arg.dundee.ac.uk``), and ``https://schema.org/`` is the
canonical Schema.org scheme (not ``http://``). Changing either silently
disconnects the graph from every consumer, so :func:`normalize_namespace`
exists to *detect* the drifted variants rather than to rewrite them.
"""

from __future__ import annotations

from typing import Optional

from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, XSD  # noqa: F401 — re-exported

# ── Canonical namespaces ────────────────────────────────────────────────────
IBIS = Namespace("http://purl.org/ibis#")
AIF = Namespace("http://www.arg.tech/aif#")
SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")
PROV = Namespace("http://www.w3.org/ns/prov#")
SCHEMA = Namespace("https://schema.org/")
EX = Namespace("http://example.org/ontology/")
NIF = Namespace("http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#")

#: Prefix → namespace, in the order they should be written into a document.
PREFIXES = {
    "ibis": IBIS,
    "aif": AIF,
    "skos": SKOS,
    "prov": PROV,
    "schema": SCHEMA,
    "ex": EX,
    "nif": NIF,
    "rdf": RDF,
    "rdfs": RDFS,
    "xsd": XSD,
}

#: Namespace drift seen in the wild. LLM output and hand-written TTL
#: occasionally emit the ``http://`` Schema.org scheme or the Dundee AIF host;
#: those IRIs are *different nodes* to rdflib, so Invariant V flags them
#: instead of silently merging them with the canonical ones.
LEGACY_NAMESPACE_ALIASES = {
    "http://schema.org/": SCHEMA,
    "http://www.arg.dundee.ac.uk/aif#": AIF,
}


#: The namespaces this module owns. A URI outside these is somebody else's.
CANONICAL_NAMESPACES = (IBIS, AIF, SKOS, PROV, SCHEMA, EX, NIF)
_CANONICAL_TEXTS = frozenset(str(ns) for ns in CANONICAL_NAMESPACES)


def _scheme_swap(text: str) -> Optional[str]:
    """``http://x`` ↔ ``https://x``. ``None`` for anything else."""
    for scheme in ("http://", "https://"):
        if text.startswith(scheme):
            return ("https://" if scheme == "http://" else "http://") + \
                text[len(scheme):]
    return None


def _register_scheme_twins(table: dict) -> None:
    """Add every entry's scheme-swapped spelling, mapping to the same canonical.

    Drift is not limited to the spellings someone thought to list. A live
    synthesis run emitted ``https://www.arg.dundee.ac.uk/aif#Claim`` while the
    table carried only the ``http://`` spelling, so ``startswith`` missed it
    and Invariant V passed 20 mis-typed nodes as canonical. Same vocabulary at
    the other scheme is a different IRI to rdflib, and this module's policy is
    one namespace per concept — so both the canonical namespaces *and* the
    legacy keys contribute their twin.

    A twin that is itself canonical is skipped: the twin of the legacy
    ``http://schema.org/`` is the canonical ``https://schema.org/``, and
    flagging that would fail every correctly-written graph.
    """
    entries = [(str(ns), ns) for ns in CANONICAL_NAMESPACES] + list(table.items())
    for spelling, canonical in entries:
        twin = _scheme_swap(spelling)
        if twin and twin not in _CANONICAL_TEXTS:
            table.setdefault(twin, canonical)


_register_scheme_twins(LEGACY_NAMESPACE_ALIASES)

# ── Predicates that carry discourse structure ───────────────────────────────
#: Directed disagreement. These are what the rebuttal invariants and the
#: reciprocity metric count.
REBUTTAL_PREDICATES = (IBIS.rebuts, AIF.conflicts)

#: Position → Issue attachment: the edge that makes a claim *responsive*.
RESPONSE_PREDICATES = (IBIS.respondsTo,)

#: Person → Position attribution.
ASSERTION_PREDICATES = (IBIS.asserts,)

#: Position → evidence.
EVIDENCE_PREDICATES = (SCHEMA.isBasedOn, SCHEMA.mentions, PROV.wasAttributedTo)

#: Position → Position endorsement: the explicit-agreement edge.
ENDORSEMENT_PREDICATES = (IBIS.endorses,)

#: Position → Position or Position → Issue support.
POSITIVE_SUPPORT_PREDICATES = (AIF.supports,)

#: The positive relational vocabulary a genre profile may use.
POSITIVE_RELATIONAL_PREDICATES = (AIF.supports, IBIS.endorses, SCHEMA.isBasedOn)

#: The collective actor in an institutional resolution.
ORGANIZATION_CLASS = SCHEMA.Organization

#: Verbatim grounding for evidence nodes (NIF 2.0).
EVIDENCE_GROUNDING_PREDICATE = NIF.anchorOf

# ── Metric-bearing vocabulary ────────────────────────────────────────────────
# The classes and properties the preset queries in `sparql.py` join over. They
# are named once, here, so that the SPARQL and the synthesis prompt are
# generated from one definition rather than two string literals that drift —
# the presets and the prompt are the two halves of the same contract, and a
# prompt that stops naming a predicate makes a metric silently report zero.
JUSTIFICATION_WEIGHT = EX.justificationWeight
DURATION_SECONDS = EX.durationSeconds
SPEECH_ACT_CLASS = EX.SpeechAct
EVIDENCE_CLASS = EX.Evidence
SPEAKER_PREDICATE = SCHEMA.speaker
CONCEPT_CLASS = SKOS.Concept

#: Single-speaker / multi-claim annotation vocabulary.  These terms extend the
#: core graph without changing the SPARQL presets: evidence remains grounded
#: by ``schema:isBasedOn`` and ``nif:anchorOf``; the additions keep speaker
#: identity, addressees, policy instruments, quantitative targets, funding
#: sources and sub-claim speech acts queryable.
POLICY_INSTRUMENT_CLASS = EX.PolicyInstrument
ADDRESSED_TO = EX.addressedTo
HAS_PART = EX.hasPart
TARGET_VALUE = EX.targetValue
FUNDING_SOURCE = EX.fundingSource
IS_BASED_ON = SCHEMA.isBasedOn

#: The properties a reified turn carries: who spoke, and for how long.
SPEECH_ACT_PREDICATES = (SPEAKER_PREDICATE, DURATION_SECONDS)


def abbreviate(iri) -> str:
    """Render an IRI as ``prefix:local`` using :data:`PREFIXES`.

    The prompt is generated from these constants, so it needs the same
    short spelling a SPARQL query would use — a prompt that says
    ``<http://example.org/ontology/justificationWeight>`` is one the model
    will paraphrase. An IRI in no declared namespace is returned unchanged
    rather than being silently mangled.
    """
    text = str(iri)
    for prefix, namespace in PREFIXES.items():
        ns = str(namespace)
        if text.startswith(ns):
            return f"{prefix}:{text[len(ns):]}"
    return text


def bind_prefixes(graph: Graph) -> Graph:
    """Bind every canonical prefix onto ``graph`` so serialization is stable.

    Called before any Turtle write, so a synthesized document declares the
    same nine prefixes every time and diffs stay readable.
    """
    for prefix, namespace in PREFIXES.items():
        graph.bind(prefix, namespace)
    return graph


def short_name(uri: object) -> str:
    """The local name of an IRI — the last path or fragment segment.

    ``http://purl.org/ibis#Issue`` → ``Issue``. Used for canvas labels and
    for the fallback label when a node carries no ``rdfs:label``.
    """
    return str(uri).split("/")[-1].split("#")[-1]


def normalize_namespace(uri: URIRef) -> Optional[URIRef]:
    """Rewrite a known-drifted namespace onto its canonical form.

    Returns the canonical IRI when ``uri`` lives in a namespace listed in
    :data:`LEGACY_NAMESPACE_ALIASES`, otherwise ``None`` — meaning "already
    canonical, or a namespace this module does not own". Returning ``None``
    rather than the input keeps the caller's intent obvious: it only acts on
    a hit.
    """
    text = str(uri)
    for legacy, canonical in LEGACY_NAMESPACE_ALIASES.items():
        if text.startswith(legacy):
            return URIRef(str(canonical) + text[len(legacy):])
    return None


def node_type(graph: Graph, uri: URIRef) -> str:
    """Classify a node by its exact primary ``rdf:type``.

    Order matters for dual-typed nodes: an Issue also carrying ``aif:I-node``
    is an Issue, a Position carrying ``aif:I-node`` is a Position, and a
    reified ``ex:SpeechAct`` carrying ``prov:Activity`` is a SpeechAct.
    ``ex:Evidence`` must not fall through to ``skos:Concept``; unknown
    instance nodes get ``ex:Resource`` instead of being mislabelled as
    thematic hubs.  This same classifier feeds the canvas and the metadata /
    VoID class inventory, so the badges reconcile with ``NODES |V|``.
    """
    types = set(graph.objects(uri, RDF.type))
    if IBIS.Issue in types:
        return "ibis:Issue"
    if IBIS.Position in types or AIF["I-node"] in types:
        return "ibis:Position"
    if EX.SpeechAct in types:
        return "ex:SpeechAct"
    if EVIDENCE_CLASS in types or EX.Evidence in types:
        return "ex:Evidence"
    if POLICY_INSTRUMENT_CLASS in types or EX.PolicyInstrument in types:
        return "ex:PolicyInstrument"
    if SCHEMA.Organization in types:
        return "schema:Organization"
    if SCHEMA.Person in types:
        return "schema:Person"
    if PROV.Activity in types:
        return "prov:Activity"
    if CONCEPT_CLASS in types or SKOS.Concept in types:
        return "skos:Concept"
    return "ex:Resource"
