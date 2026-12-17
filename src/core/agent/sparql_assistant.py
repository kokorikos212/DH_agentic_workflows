"""Natural language → SPARQL, for the educated chat above the query editor.

The studio's SPARQL Lab used to require the researcher to already know the
ontology. This module is the sub-agent behind the chat panel that sits just
above the editor: the user asks a question in their own words, the model
writes one read-only query, and the query is loaded into the editor for the
user to inspect and run.

The toolbase
------------
``SPARQL_TOOLBASE`` is the small, curated set of use cases the model is
educated with. Six of them are the Habermasian / deliberative-quality
metrics from :mod:`~talos_src.core.discourse_graph.sparql` — DQI, Jc, R,
floor time, W_hub and D_nd — copied from the canonical ``PRESET_QUERIES``
rather than retyped, so a metric cannot drift between the preset dropdown
and the assistant. The rest are the everyday questions the graph answers:
the labelled concept catalogue, raw degree centrality per concept, claims
per speaker, positions per issue, evidence, rebuttal rankings and a node
census. The degree use case is deliberately separate from the canonical
W_hub metric: it counts every edge in either direction, including metadata,
while W_hub filters those out.

Retrieval is deterministic lexical scoring (:func:`suggest_examples`), not
an embedding service: the toolbase is small and every example is a phrase a
researcher would actually type, so exact and near-exact matching is both
cheaper and easier to audit. The matched examples are injected into the
prompt as worked patterns; the model adapts them instead of inventing
predicates.

Safety
------
``validate_sparql`` rejects SPARQL Update before rdflib ever sees it and
then parses the query with ``prepareQuery`` — the same read-only posture as
the ``query_discourse_graph`` tool. A query that does not parse gets
**exactly one** repair turn; if that also fails, or the model is unreachable,
the assistant returns the closest worked example with ``fallback: True``
instead of looping or inventing a query.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..discourse_graph.sparql import PRESET_QUERIES

#: The payload cap mirrors the agent router's context cap. A graph larger
#: than this is not a graph the model should be shown; the summary is what
#: actually travels, and this only bounds parsing work.
_MAX_TTL_CHARS = 2_000_000

#: How many turns of the conversation to replay. The panel is a short
#: back-and-forth ("show me who spoke longest" → "now only for Alex"), so
#: six turns is enough to resolve pronouns without bloating the prompt.
_MAX_HISTORY_TURNS = 6
_MAX_HISTORY_CHARS = 2_000

_UPDATE_KEYWORDS = re.compile(
    r"\b(INSERT|DELETE|LOAD|CLEAR|DROP|CREATE|ADD|MOVE|COPY|WITH)\b",
    re.IGNORECASE)
_QUERY_FORMS = re.compile(
    r"\b(SELECT|ASK|CONSTRUCT|DESCRIBE)\b", re.IGNORECASE)

#: String literals, IRIs and `#` comments are removed before the update-form
#: scan. A researcher filtering on the word "delete" writes a perfectly valid
#: SELECT, and the guard must not confuse a literal with an update keyword.
_STRING_LITERAL = re.compile(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'')
_IRI = re.compile(r"<[^>\s]*>")
_LINE_COMMENT = re.compile(r"#[^\n]*")


def _code_only(query: str) -> str:
    """The query's executable keywords, with user data stripped out first."""
    without_strings = _STRING_LITERAL.sub('""', query)
    without_iris = _IRI.sub("<>", without_strings)
    return _LINE_COMMENT.sub(" ", without_iris)


_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "on", "at", "by", "for", "with", "and", "or", "from",
    "as", "into", "over", "under", "during", "than", "then", "so", "if",
    "which", "who", "whom", "whose", "what", "how", "many", "much", "more",
    "me", "my", "i", "we", "our", "you", "your", "it", "its", "this",
    "that", "these", "those", "give", "show", "list", "find", "get",
    "display", "return", "please", "can", "could", "would", "should", "do",
    "does", "did", "all", "any", "each", "has", "have", "had", "there",
    "their", "them", "he", "she", "they", "his", "her", "about", "between",
    "per", "not", "no", "yes",
})


# ── Toolbase ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SparqlExample:
    """One curated use case: the question, the explanation and the query."""

    id: str
    name: str
    description: str
    questions: Tuple[str, ...]
    query: str
    habermasian: bool = False
    keywords: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "questions": list(self.questions),
            "query": self.query,
            "habermasian": self.habermasian,
        }


def _metric(
    metric_id: str,
    preset: str,
    description: str,
    questions: Tuple[str, ...],
    keywords: Tuple[str, ...],
) -> SparqlExample:
    """Build a Habermasian example from the canonical preset query.

    Copying the query out of ``PRESET_QUERIES`` (rather than retyping it)
    is what keeps the dropdown and the assistant on the same definition.
    """
    return SparqlExample(
        id=metric_id,
        name=preset,
        description=description,
        questions=questions,
        query=PRESET_QUERIES[preset],
        habermasian=True,
        keywords=keywords,
    )


SPARQL_TOOLBASE: Tuple[SparqlExample, ...] = (
    # ── The six Habermasian / deliberative-quality metrics ──────────────
    _metric(
        "dqi",
        "Discourse Quality Index (DQI)",
        "Rank speakers by the Discourse Quality Index: mean justification "
        "weight blended 50/50 with the share of claims that draw a rebuttal.",
        (
            "Which speaker has the highest discourse quality?",
            "Who argues best?",
            "Rank the speakers by DQI.",
            "What is each speaker's discourse quality index?",
        ),
        ("discourse quality", "dqi", "best speaker", "argument quality",
         "composite score", "quality index"),
    ),
    _metric(
        "jc",
        "Claim Justification Score (Jc)",
        "Rank claims by their Claim Justification Score: the bounded weight "
        "of the evidence attached through schema:isBasedOn / schema:mentions.",
        (
            "Which claims are best supported by evidence?",
            "What is the justification score of each claim?",
            "Rank claims by Jc.",
            "Which arguments are well justified?",
        ),
        ("justification", "jc", "evidence", "supported", "well justified",
         "well-argued", "strength of evidence"),
    ),
    _metric(
        "reciprocity",
        "Discourse Reciprocity (R)",
        "Measure Discourse Reciprocity: the share of claims that are "
        "answered by a different speaker (cross-speaker interaction rate).",
        (
            "How reciprocal is the debate?",
            "Do the speakers respond to each other?",
            "What is the discourse reciprocity score?",
            "How many claims are answered by someone else?",
        ),
        ("reciprocity", "respond to each other", "cross-speaker",
         "interaction", "answered by someone else", "engagement", "r score"),
    ),
    _metric(
        "floor_time",
        "Procedural Floor Time Distribution (Ti)",
        "Rank speakers by total procedural floor time in seconds, with turn "
        "counts, from the reified ex:SpeechAct turns.",
        (
            "Who spoke the longest?",
            "How much floor time did each speaker get?",
            "Rank speakers by speaking time.",
            "What is the floor time distribution?",
        ),
        ("floor time", "speaking time", "spoke longest", "talked most",
         "who spoke", "duration", "turn count", "ti"),
    ),
    _metric(
        "hub_centrality",
        "Hub Centrality (W_hub)",
        "Rank topics by hub centrality: how many claims and relations orbit "
        "each skos:Concept.",
        (
            "Which topics does the debate orbit?",
            "What are the central concepts?",
            "Rank concepts by hub centrality.",
            "Which topic is most connected?",
        ),
        ("hub centrality", "central topic", "topics", "concepts", "orbit",
         "themes", "most connected", "w_hub"),
    ),
    _metric(
        "divergence",
        "Node Divergence (D_nd)",
        "List issues where opposing positions meet, for faction and "
        "disagreement detection.",
        (
            "Which issues are most contested?",
            "Where do opposing positions clash?",
            "Show node divergence.",
            "Which issues have competing positions?",
        ),
        ("node divergence", "contested", "competing positions",
         "disagreement", "polarised", "polarized", "factions", "clash",
         "d_nd"),
    ),
    # ── Concept catalogue and raw degree ────────────────────────────────
    SparqlExample(
        id="concept_labels",
        name="Concept Labels",
        description="List every skos:Concept with a display label, preferring "
        "skos:prefLabel, falling back to rdfs:label, and finally to the "
        "concept IRI.",
        questions=(
            "What are the concept labels?",
            "List all topics with their preferred names.",
            "Show every concept and its label.",
        ),
        query="""PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?concept (COALESCE(?prefLabel, ?rdfsLabel, STR(?concept)) AS ?displayLabel)
WHERE {
    ?concept a skos:Concept .
    OPTIONAL { ?concept skos:prefLabel ?prefLabel . }
    OPTIONAL { ?concept rdfs:label ?rdfsLabel . }
}
ORDER BY ?displayLabel""",
        keywords=("concept labels", "preflabel", "preferred label",
                  "concept names", "topic names"),
    ),
    SparqlExample(
        id="concept_degree",
        name="Concept Connections",
        description="Rank concepts by the raw number of nodes connected to "
        "them in either direction — a simple degree count, not the "
        "metadata-filtered W_hub metric.",
        questions=(
            "Which concept has the most connections?",
            "How many nodes connect to each concept?",
            "Rank concepts by degree centrality.",
        ),
        query="""PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?concept ?conceptLabel (COUNT(?connectedNode) AS ?degreeCentrality)
WHERE {
    ?concept a skos:Concept ;
             rdfs:label ?conceptLabel .
    { ?concept ?p ?connectedNode . }
    UNION
    { ?connectedNode ?p2 ?concept . }
}
GROUP BY ?concept ?conceptLabel
ORDER BY DESC(?degreeCentrality)""",
        keywords=("degree centrality", "connections", "connected nodes",
                  "raw degree", "most connections"),
    ),
    # ── Everyday graph questions ────────────────────────────────────────
    SparqlExample(
        id="speaker_claims",
        name="Claims per Speaker",
        description="Count the positions each speaker asserted.",
        questions=(
            "How many claims did each speaker make?",
            "Count the positions asserted by each speaker.",
            "Who asserted the most claims?",
        ),
        query="""PREFIX ibis: <http://purl.org/ibis#>
PREFIX schema: <https://schema.org/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?speaker ?speakerName (COUNT(DISTINCT ?claim) AS ?claimCount)
WHERE {
    ?speaker a schema:Person ;
             ibis:asserts ?claim .
    ?claim a ibis:Position .
    OPTIONAL { ?speaker rdfs:label ?speakerName . }
}
GROUP BY ?speaker ?speakerName
ORDER BY DESC(?claimCount)""",
        keywords=("claims per speaker", "how many claims", "assertions",
                  "each speaker", "asserted"),
    ),
    SparqlExample(
        id="issue_positions",
        name="Positions per Issue",
        description="Count the positions attached to every issue.",
        questions=(
            "How many positions does each issue have?",
            "Which issue attracts the most positions?",
            "List positions per issue.",
        ),
        query="""PREFIX ibis: <http://purl.org/ibis#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?issue ?issueLabel (COUNT(DISTINCT ?position) AS ?positionCount)
WHERE {
    ?issue a ibis:Issue .
    OPTIONAL { ?issue rdfs:label ?issueLabel . }
    ?position a ibis:Position ;
              ibis:respondsTo ?issue .
}
GROUP BY ?issue ?issueLabel
ORDER BY DESC(?positionCount)""",
        keywords=("positions per issue", "issues", "positions", "attracts"),
    ),
    SparqlExample(
        id="claims_with_evidence",
        name="Claims and Their Evidence",
        description="List each claim beside the evidence it is based on.",
        questions=(
            "Which evidence supports each claim?",
            "List claims and the evidence they cite.",
            "What is each claim based on?",
        ),
        query="""PREFIX ibis: <http://purl.org/ibis#>
PREFIX schema: <https://schema.org/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?claim ?claimLabel ?evidence ?evidenceLabel
WHERE {
    ?claim a ibis:Position ;
           (schema:isBasedOn|schema:mentions) ?evidence .
    OPTIONAL { ?claim rdfs:label ?claimLabel . }
    OPTIONAL { ?evidence rdfs:label ?evidenceLabel . }
}
ORDER BY ?claim""",
        keywords=("evidence", "is based on", "sources", "support", "cite"),
    ),
    SparqlExample(
        id="graph_overview",
        name="Graph Overview by RDF Type",
        description="Count the graph's nodes by RDF type.",
        questions=(
            "What does the graph contain?",
            "How many nodes are there by type?",
            "Give me an overview of the graph.",
        ),
        query="""PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>

SELECT ?type (COUNT(?node) AS ?nodeCount)
WHERE {
    ?node a ?type .
}
GROUP BY ?type
ORDER BY DESC(?nodeCount)""",
        keywords=("overview", "how many", "count", "types", "nodes",
                  "census", "contain"),
    ),
    SparqlExample(
        id="most_rebutted",
        name="Most Rebutted Claims",
        description="Rank claims by the number of rebuttals they received.",
        questions=(
            "Which claim has been rebutted the most?",
            "Which claim draws the most disagreement?",
            "Rank claims by rebuttal count.",
        ),
        query="""PREFIX ibis: <http://purl.org/ibis#>
PREFIX aif: <http://www.arg.tech/aif#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?claim ?claimLabel (COUNT(?rebuttal) AS ?rebuttalCount)
WHERE {
    ?claim a ibis:Position .
    OPTIONAL { ?claim rdfs:label ?claimLabel . }
    OPTIONAL { ?rebuttal (ibis:rebuts|aif:conflicts) ?claim . }
}
GROUP BY ?claim ?claimLabel
ORDER BY DESC(?rebuttalCount)""",
        keywords=("most rebutted", "attacked", "rebuttal", "challenged",
                  "conflict", "disagreement"),
    ),
)


# ── Retrieval ───────────────────────────────────────────────────────────────

def _normalize(text: str) -> str:
    """Lower-case, accent-fold and keep only word characters as spaces."""
    folded = unicodedata.normalize("NFKD", text or "")
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return " ".join(re.findall(r"[a-z0-9_]+", folded.lower()))


def _stem(token: str) -> str:
    """A deliberately small English plural fold; enough for this toolbase."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ses", "xes", "zes", "ches", "shes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _content_tokens(text: str) -> set:
    return {
        _stem(token)
        for token in _normalize(text).split()
        if token not in _STOPWORDS and len(token) > 1
    }


def _score(question_norm: str, question_tokens: set, example: SparqlExample) -> float:
    score = 0.0
    name_norm = _normalize(example.name)
    for alias in example.questions:
        alias_norm = _normalize(alias)
        if question_norm == alias_norm:
            score += 10.0
        elif alias_norm and (alias_norm in question_norm or question_norm in alias_norm):
            score += 5.0
    if name_norm and (name_norm in question_norm or question_norm in name_norm):
        score += 6.0

    name_tokens = _content_tokens(example.name)
    alias_tokens: set = set()
    for alias in example.questions:
        alias_tokens |= _content_tokens(alias)
    description_tokens = _content_tokens(example.description)

    score += 3.0 * len(question_tokens & name_tokens)
    score += 2.0 * len(question_tokens & alias_tokens)
    score += 1.0 * len(question_tokens & description_tokens)

    for keyword in example.keywords:
        if _normalize(keyword) in question_norm:
            score += 4.0
    return score


def suggest_examples(question: str, limit: int = 3) -> List[SparqlExample]:
    """Rank the toolbase against a natural-language question.

    Reciprocal-rank style lexical scoring: exact question matches weigh
    most, then name/alias phrase containment, then stemmed token overlap.
    Zero-score examples are dropped rather than padded in — an unrelated
    question should produce no suggestion, not the least-bad one.
    """
    question_norm = _normalize(question)
    if not question_norm:
        return []
    question_tokens = _content_tokens(question)
    ranked = []
    for index, example in enumerate(SPARQL_TOOLBASE):
        score = _score(question_norm, question_tokens, example)
        if score > 0:
            ranked.append((score, index, example))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [example for _, _, example in ranked[:max(0, limit)]]


# ── Query hygiene ───────────────────────────────────────────────────────────

def _compact(uri: object) -> str:
    from ..discourse_graph.ontology import PREFIXES

    text = str(uri)
    for prefix, namespace in PREFIXES.items():
        base = str(namespace)
        if text.startswith(base) and len(text) > len(base):
            return f"{prefix}:{text[len(base):]}"
    return f"<{text}>"


def _legacy_namespace_error(query: str) -> str:
    """Reject a query written against a known-drifted namespace.

    Same policy as the ``query_discourse_graph`` tool: rdflib accepts both
    spellings as different nodes, so a query against the old IRI silently
    matches nothing. Naming the canonical IRI lets the model repair it.
    """
    from ..discourse_graph.ontology import LEGACY_NAMESPACE_ALIASES

    for legacy, canonical in LEGACY_NAMESPACE_ALIASES.items():
        if str(legacy) in query:
            return (f"The query uses the drifted namespace <{legacy}>. This "
                    f"graph uses <{canonical}>; the other spelling matches "
                    f"nothing. Rewrite it with the canonical namespace.")
    return ""


def ensure_prefixes(query: str) -> str:
    """Prepend canonical ``PREFIX`` declarations the query uses but omits.

    The model is told the namespaces, but forgetting a declaration is the
    most common parse failure. Injecting them is safe because the canonical
    prefixes are this project's own vocabulary; a query that already
    declares one is left untouched.
    """
    from ..discourse_graph.ontology import PREFIXES

    query = (query or "").strip()
    if not query:
        return ""
    missing = []
    for prefix, namespace in PREFIXES.items():
        used = re.search(rf"\b{re.escape(prefix)}:[A-Za-z_]", query)
        declared = re.search(
            rf"(?im)^\s*PREFIX\s+{re.escape(prefix)}\s*:", query)
        if used and not declared:
            missing.append(f"PREFIX {prefix}: <{namespace}>")
    if not missing:
        return query
    return "\n".join(missing) + "\n\n" + query


def validate_sparql(query: str) -> str:
    """Return an error message, or ``""`` when the query is loadable.

    Read-only is enforced before parsing: SPARQL Update would be rejected
    by the executor anyway, but rejecting it here keeps the repair prompt
    specific ("the editor only accepts read-only queries") instead of
    surfacing a generic rdflib parse error.
    """
    if not query or not query.strip():
        return "The query is empty."
    code = _code_only(query)
    if _UPDATE_KEYWORDS.search(code):
        return ("The editor only accepts read-only SPARQL (SELECT, ASK, "
                "CONSTRUCT or DESCRIBE). SPARQL Update is not allowed.")
    if not _QUERY_FORMS.search(code):
        return ("The query must be a SELECT, ASK, CONSTRUCT or DESCRIBE "
                "query.")
    drift = _legacy_namespace_error(query)
    if drift:
        return drift
    try:
        from rdflib.plugins.sparql import prepareQuery

        prepareQuery(query)
    except Exception as exc:  # rdflib raises several unrelated types
        return f"SPARQL parse error: {exc}"
    return ""


def summarize_graph(ttl: str) -> Dict[str, Any]:
    """A compact, honest description of the active graph for the prompt.

    Parses the Turtle once (the editor already holds it, so this is cheap)
    and reports triple count plus the most common classes and predicates.
    An unparseable graph is reported as such — never guessed at.
    """
    if not ttl or not ttl.strip():
        return {"loaded": False, "triples": 0}
    import rdflib
    from rdflib.namespace import RDF

    graph = rdflib.Graph()
    try:
        graph.parse(data=ttl[:_MAX_TTL_CHARS], format="turtle")
    except Exception as exc:
        return {
            "loaded": False,
            "triples": 0,
            "error": f"The active graph is not valid Turtle: {exc}",
        }
    classes = Counter(_compact(obj) for obj in graph.objects(None, RDF.type))
    predicates = Counter(_compact(predicate) for _, predicate, _ in graph)
    return {
        "loaded": True,
        "triples": len(graph),
        "classes": [{"term": term, "count": count}
                    for term, count in classes.most_common(8)],
        "predicates": [{"term": term, "count": count}
                       for term, count in predicates.most_common(8)],
    }


# ── Prompting ───────────────────────────────────────────────────────────────

def _structure_brief() -> str:
    from ..discourse_graph.ontology import (
        ASSERTION_PREDICATES,
        EVIDENCE_PREDICATES,
        REBUTTAL_PREDICATES,
        RESPONSE_PREDICATES,
    )

    def _list(predicates: Iterable[object]) -> str:
        return ", ".join(_compact(predicate) for predicate in predicates)

    return (
        "Structure worth querying:\n"
        "  ?issue a ibis:Issue ; rdfs:label ?issueLabel .\n"
        "  ?position a ibis:Position ; ibis:respondsTo ?issue ; "
        "rdfs:label ?positionLabel .\n"
        "  ?speaker a schema:Person ; ibis:asserts ?position .\n"
        f"  directed disagreement: {_list(REBUTTAL_PREDICATES)}\n"
        f"  position → issue attachment: {_list(RESPONSE_PREDICATES)}\n"
        f"  speaker → position attribution: {_list(ASSERTION_PREDICATES)}\n"
        f"  evidence links: {_list(EVIDENCE_PREDICATES)}\n"
        "  ex:justificationWeight (xsd:float) on positions and evidence;\n"
        "  topics are skos:Concept, linked with schema:about;\n"
        "  reified turns are ex:SpeechAct with schema:speaker and "
        "ex:durationSeconds;\n"
        "  rdfs:label is a 3-7 word title, aif:claimText is verbatim wording."
    )


def _namespaces_brief() -> str:
    from ..discourse_graph.ontology import PREFIXES

    return "\n".join(
        f"  {prefix}: <{namespace}>" for prefix, namespace in PREFIXES.items())


def _graph_brief(summary: Dict[str, Any]) -> str:
    if not summary.get("loaded"):
        if summary.get("error"):
            return (f"Active graph: unavailable ({summary['error']}). "
                    "Write a query valid against the canonical ontology.")
        return ("Active graph: none was supplied. Write a query valid "
                "against the canonical ontology.")
    classes = ", ".join(f"{item['term']} ({item['count']})"
                        for item in summary.get("classes", [])) or "none"
    predicates = ", ".join(f"{item['term']} ({item['count']})"
                           for item in summary.get("predicates", [])) or "none"
    return (f"Active graph: {summary['triples']} triples. "
            f"Classes: {classes}. Predicates: {predicates}.")


def _examples_block(examples: Sequence[SparqlExample]) -> str:
    parts = []
    for index, example in enumerate(examples, 1):
        asked = " / ".join(f'"{question}"' for question in example.questions[:3])
        parts.append(
            f"[{index}] {example.name} ({example.id})\n"
            f"    Asked as: {asked}\n"
            f"    {example.description}\n"
            f"    ```sparql\n{example.query}\n    ```")
    return "\n\n".join(parts)


def _system_prompt(examples: Sequence[SparqlExample],
                   summary: Dict[str, Any]) -> str:
    return (
        "You are the SPARQL assistant of Talos Discourse Studio. You turn a "
        "researcher's natural-language question into ONE read-only SPARQL "
        "query over the Turtle discourse graph currently loaded in the "
        "editor. You are not a chat assistant: every answer is a query, and "
        "the query is loaded into the editor for the user to inspect and "
        "run.\n"
        "\n"
        "Rules:\n"
        "1. Return exactly one read-only query — SELECT for lists, counts "
        "and rankings, ASK for yes/no, CONSTRUCT or DESCRIBE for a "
        "subgraph. Never SPARQL Update.\n"
        "2. Return a JSON object with exactly two keys: "
        '{"query": "<sparql>", "explanation": "<one or two sentences on '
        'what the query returns and which ontology terms it joins>"}. '
        "No markdown fences around the JSON.\n"
        "3. Prefer the worked examples below; adapt their patterns instead "
        "of inventing vocabulary.\n"
        "4. Never invent predicates. Use the canonical namespaces and "
        "predicates listed here.\n"
        "5. If the question cannot be answered from this graph, still "
        "return the closest valid query and say what is missing in the "
        "explanation.\n"
        "\n"
        "Canonical namespaces (load-bearing — another spelling is a "
        "different node):\n"
        f"{_namespaces_brief()}\n"
        "\n"
        f"{_structure_brief()}\n"
        "\n"
        f"{_graph_brief(summary)}\n"
        "\n"
        "Worked examples from the toolbase:\n"
        "\n"
        f"{_examples_block(examples)}"
    )


# ── Model call and parsing ──────────────────────────────────────────────────

def _resolve_client(
    user_id: str,
    client,
    model: Optional[str],
    provider: Optional[str],
) -> Tuple[Any, str, str]:
    from src.llm import (
        LLMConfigurationError, build_chat_client, resolve_llm_target,
    )

    target = resolve_llm_target(user_id, model or "", provider=provider or "")
    if client is not None:
        return client, target.model, target.provider

    try:
        # The assistant is a one-shot, low-latency caller: no retries, and
        # a short timeout so a stalled endpoint cannot block the editor.
        built = build_chat_client(target, timeout=60.0, max_retries=0)
    except LLMConfigurationError as exc:
        raise RuntimeError(
            f"{exc} Save one in the Client Key Enclave first.") from exc
    return built, target.model, target.provider


def _chat(client, model: str, messages: List[Dict[str, str]], *,
          policy=None,
          reasoning_out: Optional[List[str]] = None) -> str:
    """One SPARQL-assistant completion with room for the thinking trace.

    The endpoint enables chain-of-thought by default and this chat accepts
    the same ``deep_thought`` / ``thinking_tier`` / ``reasoning_depth``
    options as every other chat surface.  The visible query JSON/SPARQL is
    extracted after stripping any inline ``<think>`` block, and the token
    budget leaves room for the private trace so reasoning cannot starve the
    query itself.
    """
    from .deepthought import (
        DeepThoughtConfig,
        create_completion,
        extract_message_reasoning,
    )

    active_policy = policy or DeepThoughtConfig.from_env()
    if active_policy.enabled:
        max_tokens = max(
            1400,
            int(active_policy.max_tokens),
            int(active_policy.thinking_budget) + 1024,
        )
    else:
        max_tokens = 1400
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": bool(active_policy.enabled),
            },
        },
    }
    if active_policy.enabled and active_policy.reasoning_effort:
        kwargs["reasoning_effort"] = active_policy.reasoning_effort
    completion = create_completion(client, kwargs)
    message = completion.choices[0].message
    content, reasoning = extract_message_reasoning(
        message, getattr(message, "content", None))
    if reasoning and reasoning_out is not None:
        reasoning_out.append(reasoning)
    content = (content or "").strip()
    if not content:
        raise RuntimeError("The model returned an empty response.")
    return content


def _strip_fences(text: str) -> str:
    match = re.search(r"```(?:sparql)?\s*(.+?)```", text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text.strip()


def _extract_payload(content: str) -> Tuple[str, str]:
    """Pull ``(query, explanation)`` out of JSON or a fenced SPARQL block."""
    text = content.strip()
    try:
        data = json.loads(text)
    except ValueError:
        data = None

    if isinstance(data, dict):
        query = _strip_fences(str(data.get("query", "")))
        explanation = str(data.get("explanation", "")).strip()
        return query, explanation
    if isinstance(data, str):
        return _strip_fences(data), ""

    match = re.search(r"```(?:sparql)?\s*(.+?)```", text,
                      re.DOTALL | re.IGNORECASE)
    if match:
        query = match.group(1).strip()
        explanation = (text[:match.start()] + text[match.end():]).strip()
        return query, explanation
    return text, ""


def _prepare(query: str) -> Tuple[str, str]:
    query = ensure_prefixes(query)
    return query, validate_sparql(query)


def _repair_message(previous: str, error: str) -> str:
    return (
        "The query could not be parsed and loaded into the editor:\n"
        f"{error}\n"
        "\n"
        "Your previous answer was:\n"
        f"{previous[:4000]}\n"
        "\n"
        "Rewrite it as one valid read-only SPARQL query. Return only JSON: "
        '{"query": "...", "explanation": "..."} — no fences.'
    )


def _result(
    ok: bool,
    *,
    query: str = "",
    explanation: str = "",
    examples: Sequence[SparqlExample] = (),
    fallback: bool = False,
    error: str = "",
    model: str = "",
    provider: str = "",
    graph: Optional[Dict[str, Any]] = None,
    deep_thought: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload = {
        "ok": ok,
        "query": query,
        "explanation": explanation,
        "examples": [example.to_dict() for example in examples],
        "fallback": fallback,
        "error": error,
        "model": model,
        "provider": provider,
        "graph": graph or {"loaded": False, "triples": 0},
    }
    if deep_thought is not None:
        payload["deep_thought"] = deep_thought
    return payload


# ── Entry point ─────────────────────────────────────────────────────────────

def ask_sparql_assistant(
    question: str,
    *,
    user_id: str = "",
    project_id: str = "",
    ttl: str = "",
    history: Optional[Sequence[Dict[str, Any]]] = None,
    client=None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    deep_thought: Optional[bool] = None,
    thinking_tier: Optional[str] = None,
    reasoning_depth: Optional[str] = None,
) -> Dict[str, Any]:
    """Turn one natural-language question into one loadable SPARQL query.

    ``client``/``model``/``provider`` are injection seams for tests and for
    callers that already hold a configured client; production callers omit
    them and the function resolves the user's provider, key and base URL
    exactly as the main agent router does.

    ``deep_thought`` / ``thinking_tier`` / ``reasoning_depth`` follow the
    same slow-System-2 contract as the other chats (deep thinking is on by
    default).

    Failure policy: one repair turn after an invalid query, then the closest
    worked example with ``fallback: True``. When no example matches and the
    model is unavailable, ``ok`` is False — an honest failure beats loading
    an unrelated query into the editor.
    """
    from .deepthought import apply_protocol, deepthought_event
    from .language import resolve_prompt_language
    from .persona_prompt_compiler import resolve_thinking_policy

    question = (question or "").strip()
    ttl = ttl if isinstance(ttl, str) else ""
    if not isinstance(history, (list, tuple)):
        history = []
    summary = summarize_graph(ttl)
    if not question:
        return _result(
            False,
            error="Ask a question about the active graph first.",
            graph=summary,
        )

    policy, _use_deep = resolve_thinking_policy(
        question,
        deep_thought=deep_thought,
        thinking_tier=thinking_tier,
        reasoning_depth=reasoning_depth,
    )
    reasoning_parts: List[str] = []

    suggested = suggest_examples(question, limit=4)
    prompt_examples: List[SparqlExample] = []
    seen = set()
    for example in [e for e in SPARQL_TOOLBASE if e.habermasian] + list(suggested):
        if example.id not in seen:
            seen.add(example.id)
            prompt_examples.append(example)

    system_prompt = _system_prompt(prompt_examples, summary)
    if policy.enabled:
        system_prompt = apply_protocol(
            system_prompt,
            language=resolve_prompt_language(question),
            config=policy,
            surface="agent",
        )
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt}
    ]
    for item in (history or [])[-_MAX_HISTORY_TURNS:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            messages.append({
                "role": role,
                "content": content.strip()[:_MAX_HISTORY_CHARS],
            })
    messages.append({"role": "user", "content": f"Question: {question}"})

    failure = ""
    model_name = ""
    provider_name = ""
    last_error = ""
    query = ""
    explanation = ""

    try:
        active_client, model_name, provider_name = _resolve_client(
            user_id, client, model, provider)
        raw = _chat(active_client, model_name, messages,
                    policy=policy, reasoning_out=reasoning_parts)
        query, explanation = _extract_payload(raw)
        query, last_error = _prepare(query)

        if last_error:
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": _repair_message(raw, last_error)},
            ]
            raw = _chat(active_client, model_name, messages,
                        policy=policy, reasoning_out=reasoning_parts)
            query, explanation = _extract_payload(raw)
            query, last_error = _prepare(query)

        if not last_error:
            reasoning_text = "\n\n".join(dict.fromkeys(
                part.strip() for part in reasoning_parts if part.strip()))
            return _result(
                True,
                query=query,
                explanation=explanation or (
                    "The query was generated from the active graph and the "
                    "canonical ontology."),
                examples=suggested,
                model=model_name,
                provider=provider_name,
                graph=summary,
                deep_thought=deepthought_event(policy, reasoning_text),
            )
        failure = last_error
    except Exception as exc:  # network, auth, missing key, empty response
        failure = str(exc) or exc.__class__.__name__

    if suggested:
        best = suggested[0]
        return _result(
            True,
            query=best.query,
            explanation=(
                f"The language model could not produce a query ({failure}). "
                f"Loaded the closest worked example instead: {best.name}. "
                f"{best.description} Review it before running."),
            examples=suggested,
            fallback=True,
            error=failure,
            model=model_name,
            provider=provider_name,
            graph=summary,
        )

    return _result(
        False,
        error=(f"The language model could not produce a query ({failure}) "
               "and no toolbase example matches this question."),
        model=model_name,
        provider=provider_name,
        graph=summary,
    )
