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

from typing import Dict

# ── Canonical SPARQL Presets ──────────────────────────────────────────────────
PRESET_QUERIES: Dict[str, str] = {
    "Node Divergence (D_nd)": """PREFIX ibis: <http://purl.org/ibis#>
PREFIX aif: <http://www.arg.tech/aif#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?issueLabel ?faction1 ?pos1Label ?pos2Label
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

SELECT ?concept ?conceptLabel (COUNT(DISTINCT ?neighbour) AS ?degreeCentrality)
WHERE {
  ?concept a skos:Concept ;
           rdfs:label ?conceptLabel .
  { ?concept ?p ?neighbour . FILTER(?p NOT IN (rdf:type, rdfs:label)) }
  UNION
  { ?neighbour ?p2 ?concept . FILTER(?p2 NOT IN (rdf:type, rdfs:label)) }
}
GROUP BY ?concept ?conceptLabel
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
               (COUNT(DISTINCT ?evidence) AS ?rawEvidenceCount)
               (SUM(COALESCE(xsd:float(?ew), 0.0)) AS ?rawEvidenceWeight)
        WHERE {
            ?claim (schema:isBasedOn|schema:mentions) ?evidence .
            ?evidence ex:justificationWeight ?ew .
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
    import pandas as pd

    try:
        from src.queries import execute_sparql  # Digital_Humanities
    except ImportError:
        return _execute_locally(ttl_content, sparql_query)
    return execute_sparql(ttl_content, sparql_query)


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
