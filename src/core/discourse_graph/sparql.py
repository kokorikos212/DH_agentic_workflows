"""The deliberative-quality metrics, as SPARQL over the discourse graph.

Each entry in :data:`PRESET_QUERIES` is a metric from the deliberation-quality
literature expressed directly against the ontology in
:mod:`~talos_src.core.discourse_graph.ontology`. They are the operational
definitions the rest of the system is measured by, which is why they live
beside the graph builder rather than in the frontend: a metric whose query is
not readable next to the vocabulary it joins over is a number nobody can
audit. ``docs/EXPLAINABILITY_GRAPH.md`` documents the derivation of each.

======================================  ==========================================
Preset                                  Reads
======================================  ==========================================
``Discourse Quality Index (DQI)``       Per speaker: mean assertion strength
                                        (``ex:justificationWeight``) blended
                                        50/50 with rebuttal rate.
``Claim Justification Score (Jc)``      Per claim: weight of supporting
                                        evidence, bounded at 1.0.
``Discourse Reciprocity (R)``           Cross-speaker interaction rate —
                                        the share of claims answered by
                                        someone else.
``Procedural Floor Time Distribution``  Speaking seconds per participant from
                                        reified ``ex:SpeechAct`` turns.
``Hub Centrality (W_hub)``              Degree centrality of each
                                        ``skos:Concept`` — which topics the
                                        debate actually orbits.
``Node Divergence (D_nd)``              Issue → competing positions, for
                                        faction detection.
======================================  ==========================================

Execution is delegated
----------------------
The queries are this repository's; the *executor* is not. Running SPARQL is
Digital_Humanities' job (``src.queries.execute_sparql``) — one engine, already
phase-aware about parse vs. query errors, already covered by
``tests/test_queries.py``. :func:`execute_query` is the studio-side entry
point that reaches it, so callers import a name that belongs to this
subsystem instead of knowing where the engine lives.
"""

from __future__ import annotations

from typing import Any, Dict

from .invariants import health_fields

# ── Canonical SPARQL Presets ──────────────────────────────────────────────────
PRESET_QUERIES: Dict[str, str] = {
    "Node Divergence (D_nd)": """PREFIX ibis: <http://purl.org/ibis#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?issueLabel ?pos1Label ?pos2Label
WHERE {
  ?issue a ibis:Issue ;
         rdfs:label ?issueLabel .

  ?pos1 ibis:respondsTo ?issue ;
        rdfs:label ?pos1Label ;
        ibis:rebuts ?pos2 .

  ?pos2 ibis:respondsTo ?issue ;
        rdfs:label ?pos2Label .
}""",

    "Hub Centrality (W_hub)": """PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>

SELECT ?concept (SAMPLE(?lbl) AS ?conceptLabel)
       (COUNT(DISTINCT ?neighbour) AS ?degreeCentrality)
WHERE {
  ?concept a skos:Concept ;
           rdfs:label ?lbl .
  { ?concept ?p ?neighbour .
    FILTER(?p NOT IN (rdf:type, rdfs:label) && !isLiteral(?neighbour)) }
  UNION
  { ?neighbour ?p2 ?concept . FILTER(?p2 NOT IN (rdf:type, rdfs:label)) }
}
GROUP BY ?concept
ORDER BY DESC(?degreeCentrality)""",

    "Discourse Quality Index (DQI)": """PREFIX ex: <http://example.org/ontology/>
PREFIX ibis: <http://purl.org/ibis#>
PREFIX aif: <http://www.arg.tech/aif#>
PREFIX schema: <https://schema.org/>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>

SELECT ?speaker
       (COUNT(?claim) AS ?totalClaims)
       (AVG(COALESCE(?claimWeight, 0.0e0)) AS ?meanJustification)
       (SUM(COALESCE(?rebuttalEdges, 0)) AS ?rebuttalCount)
       (SUM(IF(COALESCE(?rebuttalEdges, 0) > 0, 1, 0)) AS ?rebuttingClaims)
       (xsd:float(0.5 * AVG(COALESCE(?claimWeight, 0.0e0))
        + 0.5 * (SUM(IF(COALESCE(?rebuttalEdges, 0) > 0, 1, 0)) / COUNT(?claim)))
        AS ?compositeDQI)
WHERE {
    {
        SELECT ?speaker ?claim
               (MAX(COALESCE(xsd:float(?w), 0.0)) AS ?claimWeight)
               (COUNT(DISTINCT ?otherClaim) AS ?rebuttalEdges)
        WHERE {
            ?speaker a schema:Person ;
                     ibis:asserts ?claim .
            ?claim a ibis:Position .
            OPTIONAL { ?claim ex:justificationWeight ?w . }
            OPTIONAL { ?claim (ibis:rebuts|aif:conflicts) ?otherClaim . }
        }
        GROUP BY ?speaker ?claim
    }
}
GROUP BY ?speaker
HAVING (COUNT(?claim) > 0)
ORDER BY DESC(?compositeDQI)""",

    "Claim Justification Score (Jc)": """PREFIX ex: <http://example.org/ontology/>
PREFIX ibis: <http://purl.org/ibis#>
PREFIX schema: <https://schema.org/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>

SELECT ?claim ?labelSample ?evidenceCount ?directWeight ?evidenceWeight
       ?rawJustification ?boundedJustificationScore
WHERE {
    {
        SELECT ?claim
               (SAMPLE(?label) AS ?labelSample)
               (MAX(COALESCE(xsd:float(?dw), 0.0)) AS ?directWeight)
        WHERE {
            ?claim a ibis:Position ;
                   rdfs:label ?label .
            OPTIONAL { ?claim ex:justificationWeight ?dw . }
        }
        GROUP BY ?claim
        HAVING (COUNT(?label) > 0)
    }
    OPTIONAL {
        SELECT ?claim
               (COUNT(?evidence) AS ?rawEvidenceCount)
               (SUM(?evidenceWeight) AS ?rawEvidenceWeight)
        WHERE {
            {
                SELECT ?claim ?evidence
                       (MAX(COALESCE(xsd:float(?ew), 0.0)) AS ?evidenceWeight)
                WHERE {
                    ?claim (schema:isBasedOn|schema:mentions) ?evidence .
                    ?evidence ex:justificationWeight ?ew .
                    FILTER NOT EXISTS { ?evidence a ibis:Position }
                }
                GROUP BY ?claim ?evidence
            }
        }
        GROUP BY ?claim
    }
    BIND(COALESCE(?rawEvidenceCount, 0) AS ?evidenceCount)
    BIND(COALESCE(?rawEvidenceWeight, 0.0) AS ?evidenceWeight)
    BIND(IF(?evidenceCount > 0, ?evidenceWeight, ?directWeight) AS ?rawJustification)
    BIND(IF(?rawJustification > 1.0, 1.0, ?rawJustification) AS ?boundedJustificationScore)
}
ORDER BY DESC(?boundedJustificationScore)""",

    "Discourse Reciprocity (R)": """PREFIX ibis: <http://purl.org/ibis#>
PREFIX aif: <http://www.arg.tech/aif#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>

SELECT
    ?totalClaims
    ?crossSpeakerInteractions
    (IF(?totalClaims > 0, xsd:float(?crossSpeakerInteractions) / xsd:float(?totalClaims), 0.0) AS ?reciprocityScore)
WHERE {
    {
        SELECT (COUNT(DISTINCT ?c) AS ?totalClaims) WHERE {
            ?c a ibis:Position .
        }
    }
    {
        SELECT (COUNT(DISTINCT ?interaction) AS ?crossSpeakerInteractions) WHERE {
            VALUES ?predicate { ibis:rebuts aif:conflicts ibis:respondsTo ibis:reframes }

            ?c1 ?predicate ?c2 .
            ?s1 ibis:asserts ?c1 .
            ?s2 ibis:asserts ?c2 .

            FILTER(?s1 != ?s2)

            BIND(CONCAT(STR(?c1), "->", STR(?predicate), "->", STR(?c2)) AS ?interaction)
        }
    }
}""",

    "Procedural Floor Time Distribution (Ti)": """PREFIX ex: <http://example.org/ontology/>
PREFIX schema: <https://schema.org/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>

SELECT ?speaker
       (SAMPLE(?turnSpeakerName) AS ?speakerName)
       (SUM(COALESCE(?turnDuration, 0.0)) AS ?totalFloorTimeSeconds)
       (COUNT(?turn) AS ?turnCount)
WHERE {
    {
        SELECT ?speaker ?turn
               (MAX(COALESCE(xsd:float(?d), 0.0)) AS ?turnDuration)
               (SAMPLE(?lbl) AS ?turnSpeakerName)
        WHERE {
            ?turn a ex:SpeechAct ;
                  schema:speaker ?speaker ;
                  ex:durationSeconds ?d .
            OPTIONAL { ?speaker rdfs:label ?lbl . }
        }
        GROUP BY ?speaker ?turn
    }
}
GROUP BY ?speaker
HAVING (COUNT(?turn) > 0)
ORDER BY DESC(?totalFloorTimeSeconds)"""
}


def execute_query(ttl_content: str, sparql_query: str):
    """Run a SPARQL query against a Turtle document, returning a DataFrame.

    Delegates to Digital_Humanities' ``execute_sparql`` — the canonical engine
    for this workspace. It reports failures phase-aware (``input`` / ``parse``
    / ``query``) in an ``Error`` + ``Phase`` row instead of raising, and
    returns a genuinely empty frame for a query with no matches, so callers
    can tell "no results" apart from "the query was wrong".

    A local rdflib path exists only for the case where the engine package is
    not on ``sys.path`` at all (a bare ``import`` of this module outside the
    application). It is not a simulator: on a failure it reports the error,
    and it never invents result rows. An earlier revision of this module
    returned canned DataFrames of plausible-looking speakers and scores when
    rdflib was unavailable — fabricated deliberation metrics presented as
    query output, which is worse than an error and has been removed.
    """
    try:
        from src.queries import execute_sparql  # Digital_Humanities
    except ImportError:
        return _execute_locally(ttl_content, sparql_query)
    return execute_sparql(ttl_content, sparql_query)


def evaluate_presets(ttl_content: str, genre=None) -> Dict[str, Any]:
    """Run every preset against one Turtle document and report each outcome.

    The batch is *per-preset*, not all-or-nothing: a document that defeats one
    query still answers the other five, and the one that failed says so with
    the phase it failed in. That distinction matters here because the presets
    read different parts of the graph — a deliberation with no reified turns
    has no floor time to report but plenty of claim structure.

    ``ok`` means the document parsed and at least one preset produced rows; it
    is not a claim about every preset. Callers decide what a partial report
    means for them. ``is_fallback`` says the document is the benchmark graph
    synthesis substitutes when extraction fails, which is the one case where
    a complete set of plausible metrics describes no real deliberation.

    The document is parsed once, up front, for two reasons: an unparseable
    document is a failure of the whole call rather than of six independent
    queries, and the graph that comes out is what ``health_fields`` needs to
    compute procedural equality without parsing the same Turtle again.
    """
    import rdflib

    is_fallback = _is_canonical_fallback(ttl_content)
    graph = rdflib.Graph()
    try:
        graph.parse(data=ttl_content, format="turtle")
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Turtle parse failed: {exc}",
            "phase": "parse",
            "is_fallback": is_fallback,
            "health": health_fields(ttl_content, genre=genre),
        }

    results: Dict[str, Any] = {}
    any_rows = False

    for name, query in PRESET_QUERIES.items():
        df = execute_query(ttl_content, query)
        if "Error" in df.columns:
            row = df.iloc[0]
            results[name] = {
                "ok": False,
                "error": str(row.get("Error", "")),
                "phase": str(row.get("Phase", "query")),
            }
            continue
        rows = df.fillna("").values.tolist()
        results[name] = {
            "ok": True,
            "columns": [str(column) for column in df.columns],
            "rows": rows,
        }
        if rows:
            any_rows = True

    return {
        "ok": any_rows,
        "is_fallback": is_fallback,
        "health": health_fields(ttl_content, graph, genre=genre),
        "results": results,
    }


def _is_canonical_fallback(ttl_content: str) -> bool:
    """True when this document is the benchmark graph extraction falls back to.

    Compared with whitespace collapsed, so a reindented copy of the benchmark
    is still recognised. The comparison is textual rather than graph-isomorphic
    because the only producer of this document is the fallback branch itself,
    which assigns the constant directly.
    """
    from .builder import CANONICAL_BUDGET_TTL

    def collapsed(text: str) -> str:
        return " ".join(text.split())

    return bool(ttl_content.strip()) and collapsed(ttl_content) == collapsed(
        CANONICAL_BUDGET_TTL)


def _execute_locally(ttl_content: str, sparql_query: str):
    """Minimal rdflib executor used only when the DH engine is unimportable."""
    import pandas as pd

    if not ttl_content or not ttl_content.strip():
        return pd.DataFrame([{"Error": "Empty RDF document.",
                              "Phase": "input"}])
    if not sparql_query or not sparql_query.strip():
        return pd.DataFrame([{"Error": "Empty SPARQL query.", "Phase": "input"}])

    import rdflib

    graph = rdflib.Graph()
    try:
        graph.parse(data=ttl_content, format="turtle")
    except Exception as exc:
        return pd.DataFrame([{"Error": f"Turtle parse failed: {exc}",
                              "Phase": "parse"}])
    try:
        results = graph.query(sparql_query)
    except Exception as exc:
        return pd.DataFrame([{"Error": f"SPARQL query failed: {exc}",
                              "Phase": "query"}])

    if isinstance(results, bool):  # ASK
        return pd.DataFrame({"Result": [str(results)]})
    if not hasattr(results, "vars") or results.vars is None:  # CONSTRUCT/DESCRIBE
        return pd.DataFrame({"Graph": [str(results.serialize(format="turtle"))]})
    columns = [str(var) for var in results.vars]
    rows = [[str(value) if value is not None else "" for value in row]
            for row in results]
    return pd.DataFrame(rows, columns=columns)
