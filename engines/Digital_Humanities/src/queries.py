"""
Case-aware SPARQL query registry mapped to pre-computed benchmark cases.

Each case exposes one or more use-case-specific queries.
"""

import rdflib
import pandas as pd
from typing import Dict

from src.namespaces import sparql_prefixes

# ── Case-query registry ─────────────────────────────────────────────────────

_CASE_ALIASES: Dict[str, str] = {
    "bench_1_1_rebuttal": "Case 1: University Budget Debate",
    "bench_5_2_nested_conditional": "Case 2: Modal & Conditional Claims (Dr. Aris)",
    "ex_ontology_basic": "Case 3: Reified Events (Dr. Chen Presentation)",
}

CASE_QUERIES: Dict[str, Dict[str, str]] = {
    "Case 1: University Budget Debate": {
        "Use Case 1: Conflict Density Indexing": """
PREFIX ibis:   <http://purl.org/ibis#>
PREFIX aif:    <http://www.arg.tech/aif#>
PREFIX prov:   <http://www.w3.org/ns/prov#>
PREFIX schema: <http://schema.org/>
PREFIX rdfs:   <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?issueLabel ?speakerLabel ?positionLabel ?targetPositionLabel
WHERE {
  ?issue a ibis:Issue ;
         rdfs:label ?issueLabel .

  ?position a ibis:Position ;
            ibis:respondsTo ?issue ;
            rdfs:label ?positionLabel ;
            prov:wasAttributedTo ?speaker .

  ?speaker rdfs:label ?speakerLabel .

  OPTIONAL {
    ?position ibis:rebuts ?targetPosition .
    ?targetPosition rdfs:label ?targetPositionLabel .
  }
}
ORDER BY ?issueLabel ?speakerLabel
""",
        "Use Case 2: Policy Need vs. Priority Audit (Auto-Bound Entities)": """
PREFIX ibis:   <http://purl.org/ibis#>
PREFIX schema: <http://schema.org/>
PREFIX rdfs:   <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?issueLabel ?entity ?entityLabel ?entityType
WHERE {
  ?issue a ibis:Issue ;
         rdfs:label ?issueLabel .

  ?issue schema:about ?entity .

  ?entity rdfs:label ?entityLabel ;
          a ?entityType .
}
""",
    },

    "Case 2: Modal & Conditional Claims (Dr. Aris)": {
        "Use Case 1: Reified Claims & Speaker Attribution": """
PREFIX ibis:   <http://purl.org/ibis#>
PREFIX aif:    <http://www.arg.tech/aif#>
PREFIX prov:   <http://www.w3.org/ns/prov#>
PREFIX schema: <http://schema.org/>
PREFIX rdfs:   <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?speakerName ?jobTitle ?shortClaimLabel ?fullClaimText
WHERE {
  ?speaker a schema:Person ;
           rdfs:label ?speakerName ;
           ibis:asserts ?claim .

  OPTIONAL { ?speaker schema:jobTitle ?jobTitle . }

  ?claim a ibis:Position ;
         rdfs:label ?shortClaimLabel ;
         aif:claimText ?fullClaimText .
}
""",
        "Use Case 2: Protasis/Apodosis Sub-Triple Decomposition": """
PREFIX ibis:   <http://purl.org/ibis#>
PREFIX aif:    <http://www.arg.tech/aif#>
PREFIX schema: <http://schema.org/>
PREFIX rdfs:   <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?claimLabel ?subEntityLabel ?relation ?targetEntityLabel
WHERE {
  ?claim a aif:I-node ;
         rdfs:label ?claimLabel ;
         schema:about ?subEntity .

  ?subEntity rdfs:label ?subEntityLabel .

  OPTIONAL {
    ?subEntity ?relation ?targetEntity .
    ?targetEntity rdfs:label ?targetEntityLabel .
    FILTER(?relation != rdfs:label && ?relation != <http://www.w3.org/1999/02/22-rdf-syntax-ns#type>)
  }
}
""",
    },

    "Talos General SPARQL Presets": {
        "Explore All Triples (LIMIT 10)": """
SELECT * WHERE { ?s ?p ?o } LIMIT 10
""",
        "List All Entity Types": """
SELECT DISTINCT ?type WHERE { ?s a ?type }
""",
        "List Labels (LIMIT 20)": """
SELECT ?s ?label WHERE { ?s rdfs:label ?label } LIMIT 20
""",
        "CONSTRUCT Sub-Graph (LIMIT 50)": """
CONSTRUCT { ?s ?p ?o } WHERE { ?s ?p ?o } LIMIT 50
""",
    },

    "Democratic Quality Metrics (Q)": {
        # Prefixes resolved from src/namespaces.py (single source of truth)
        "Q1: Claim Justification Score (Jc)": sparql_prefixes(("ex", "ibis", "schema", "rdfs", "xsd")) + """

SELECT
    ?claim
    (SAMPLE(?claimLabel) AS ?labelSample)
    (COUNT(DISTINCT ?evidence) AS ?evidenceCount)
    (SUM(COALESCE(xsd:float(?weight), 0.0)) AS ?rawJustification)
    (IF(SUM(COALESCE(xsd:float(?weight), 0.0)) > 1.0, 1.0, SUM(COALESCE(xsd:float(?weight), 0.0))) AS ?boundedJustificationScore)
WHERE {
    ?claim a ibis:Position ;
           rdfs:label ?claimLabel .

    OPTIONAL {
        ?claim (schema:isBasedOn|schema:mentions) ?evidence .
        ?evidence ex:justificationWeight ?weight .
    }
}
GROUP BY ?claim
ORDER BY DESC(?boundedJustificationScore)
""",
        "Q2: Discourse Reciprocity (R)": sparql_prefixes(("ex", "ibis", "aif", "xsd")) + """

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
}
""",
        "Q3: Procedural Floor Time Distribution (Ti)": sparql_prefixes(("ex", "schema", "rdfs", "xsd")) + """

SELECT
    ?speaker
    (SAMPLE(?speakerNameStr) AS ?speakerName)
    (SUM(COALESCE(xsd:float(?duration), 0.0)) AS ?totalFloorTimeSeconds)
    (COUNT(?turn) AS ?turnCount)
WHERE {
    ?turn a ex:SpeechAct ;
          schema:speaker ?speaker ;
          ex:durationSeconds ?duration .

    OPTIONAL {
        ?speaker rdfs:label ?speakerNameLbl .
        BIND(STR(?speakerNameLbl) AS ?speakerNameStr)
    }
}
GROUP BY ?speaker
ORDER BY DESC(?totalFloorTimeSeconds)
""",
        "Q4: Aggregate Quality of Democracy Dashboard (Q)": sparql_prefixes(("ex", "ibis", "schema", "xsd")) + """

SELECT
    (COUNT(DISTINCT ?claim) AS ?totalClaims)
    (COUNT(DISTINCT ?justifiedClaim) AS ?justifiedClaimsCount)
    (AVG(COALESCE(xsd:float(?weight), 0.0)) AS ?averageEvidenceWeight)
WHERE {
    ?claim a ibis:Position .
    OPTIONAL {
        ?claim (schema:mentions|schema:isBasedOn)+ ?evidence .
        ?evidence ex:justificationWeight ?weight .
        BIND(?claim AS ?justifiedClaim)
    }
}
""",
        "Q5: Substantive Deliberation Index (Q_delib)": sparql_prefixes(("ex", "ibis", "aif", "schema", "xsd")) + """

SELECT
    ?avgJustification
    ?reciprocityScore
    (?avgJustification * ?reciprocityScore AS ?qDelibIndex)
WHERE {
    # 1. Mean Justification (defensive float casting)
    {
        SELECT (AVG(?boundedJ) AS ?avgJustification) WHERE {
            SELECT ?claim (IF(SUM(COALESCE(xsd:float(?w), 0.0)) > 1.0, 1.0, SUM(COALESCE(xsd:float(?w), 0.0))) AS ?boundedJ) WHERE {
                ?claim a ibis:Position .
                OPTIONAL {
                    ?claim (schema:isBasedOn|schema:mentions) ?ev .
                    ?ev ex:justificationWeight ?w .
                }
            }
            GROUP BY ?claim
        }
    }

    # 2. Reciprocity Index (division guarded against zero claims)
    {
        SELECT
            ?totalClaims
            ?crossInteractions
            (IF(?totalClaims > 0, xsd:float(?crossInteractions) / xsd:float(?totalClaims), 0.0) AS ?reciprocityScore)
        WHERE {
            { SELECT (COUNT(DISTINCT ?c) AS ?totalClaims) WHERE { ?c a ibis:Position . } }
            {
                SELECT (COUNT(DISTINCT ?link) AS ?crossInteractions) WHERE {
                    VALUES ?p { ibis:rebuts aif:conflicts ibis:respondsTo ibis:reframes }
                    ?c1 ?p ?c2 .
                    ?s1 ibis:asserts ?c1 .
                    ?s2 ibis:asserts ?c2 .
                    FILTER(?s1 != ?s2)
                    BIND(CONCAT(STR(?c1), STR(?p), STR(?c2)) AS ?link)
                }
            }
        }
    }
}
""",
        "Q6: Claim Context Inspection (Debug)": sparql_prefixes(("ex", "ibis", "aif", "schema", "rdfs")) + """

SELECT ?speakerName ?shortClaimLabel ?fullClaimText
WHERE {
  ?speaker a schema:Person ;
           rdfs:label ?speakerName ;
           ibis:asserts ?claim .

  ?claim a ibis:Position ;
         rdfs:label ?shortClaimLabel .

  OPTIONAL { ?claim aif:claimText ?fullClaimText . }
}
ORDER BY ?speakerName
""",
    },

    "Case 3: Reified Events (Dr. Chen Presentation)": {
        "Use Case 1: Event-Centric Activity Resolution": """
PREFIX prov:   <http://www.w3.org/ns/prov#>
PREFIX schema: <http://schema.org/>
PREFIX xsd:    <http://www.w3.org/2001/XMLSchema#>
PREFIX rdfs:   <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?activityLabel ?agentName ?locationName ?startTime ?usedArtifact
WHERE {
  ?activity a prov:Activity ;
            rdfs:label ?activityLabel ;
            prov:wasAssociatedWith ?agent .

  ?agent rdfs:label ?agentName .

  OPTIONAL {
    ?activity schema:location ?location .
    ?location rdfs:label ?locationName .
  }

  OPTIONAL { ?activity prov:startedAtTime ?startTime . }
  OPTIONAL {
    ?activity prov:used ?artifact .
    ?artifact rdfs:label ?usedArtifact .
  }
}
""",
    },
}

# Flattened for backward-compatible dropdown access
PRESET_SPARQL_QUERIES: Dict[str, str] = {}
for _case_queries in CASE_QUERIES.values():
    PRESET_SPARQL_QUERIES.update(_case_queries)


# ── SPARQL executor ─────────────────────────────────────────────────────────

def execute_sparql(ttl_code: str, query_str: str) -> pd.DataFrame:
    """Execute a SPARQL query against a Turtle string and return a DataFrame.

    Error tracking is **phase-aware** and logged to the terminal:

    - **Input phase** — empty TTL or query → ``phase: "input"`` error.
    - **Parse phase** — Turtle syntax errors → ``phase: "parse"`` with the
      parser message.
    - **Execution phase** — SPARQL syntax/semantic errors → ``phase: "query"``
      with the engine message.

    Failed queries return a one-row DataFrame with columns ``Error`` and
    ``Phase``.  Successful queries with zero matches return a genuinely
    empty DataFrame (distinguishable via ``df.empty`` and no ``Error``
    column).
    """
    from src.debug_utils import log

    if not ttl_code or not query_str:
        log("SPARQL", "empty input — no TTL or no query string")
        return pd.DataFrame([{
            "Error": "SPARQL execution skipped: empty TTL or query string.",
            "Phase": "input",
        }])

    g = rdflib.Graph()

    # ── Phase 1: parse the Turtle ──────────────────────────────────────
    try:
        g.parse(data=ttl_code, format="turtle")
    except Exception as exc:
        msg = f"Turtle parse failed: {exc}"
        log("SPARQL", f"PARSE ERROR — {msg[:150]}")
        return pd.DataFrame([{"Error": msg, "Phase": "parse"}])

    log("SPARQL", f"parsed {len(g):,} triples")

    # ── Phase 2: execute the query ─────────────────────────────────────
    try:
        results = g.query(query_str)

        # ASK queries → single boolean cell
        if isinstance(results, bool):
            log("SPARQL", f"query OK — ASK result: {results}")
            return pd.DataFrame({"Result": [str(results)]})

        # CONSTRUCT / DESCRIBE → serialize the result graph
        if not hasattr(results, "vars") or results.vars is None:
            n_triples = len(results) if hasattr(results, "__len__") else "?"
            log("SPARQL", f"query OK — CONSTRUCT/DESCRIBE graph ({n_triples} triples)")
            try:
                ttl = results.serialize(format="turtle") or ""
            except Exception:
                ttl = str(results)
            return pd.DataFrame({"Graph": [ttl]})

        cols = [str(var) for var in results.vars]
        data = [[str(val) if val is not None else "" for val in row] for row in results]
        df = pd.DataFrame(data, columns=cols)
    except Exception as exc:
        msg = f"SPARQL query failed: {exc}"
        log("SPARQL", f"QUERY ERROR — {msg[:150]}")
        return pd.DataFrame([{"Error": msg, "Phase": "query"}])

    if df.empty:
        log("SPARQL", f"query OK — 0 matches ({len(cols)} vars)")
    else:
        log("SPARQL", f"query OK — {len(df):,} row(s) × {len(cols)} col(s)")
    return df


# ── Metadata extraction (Talos viewer) ──────────────────────────────────────


def compute_ttl_metadata(ttl_code: str) -> dict:
    """Parse a TTL string and return graph statistics + namespace info.

    Returns a dict with keys: ``total_triples``, ``object_properties``,
    ``data_properties``, ``annotation_properties``, ``namespaces``.
    """
    if not ttl_code or not ttl_code.strip():
        return {"total_triples": 0, "object_properties": 0,
                "data_properties": 0, "annotation_properties": 0,
                "namespaces": [], "error": "No RDF data."}

    import rdflib
    from rdflib import URIRef

    g = rdflib.Graph()
    try:
        g.parse(data=ttl_code, format="turtle")
    except Exception as e:
        return {"total_triples": 0, "object_properties": 0,
                "data_properties": 0, "annotation_properties": 0,
                "namespaces": [], "error": str(e)}

    obj, data, ann = set(), set(), set()
    for s, p, o in g:
        if isinstance(o, URIRef):
            obj.add(str(p))
        elif "label" in str(p).lower() or "comment" in str(p).lower():
            ann.add(str(p))
        else:
            data.add(str(p))

    ns_list = [{"prefix": p, "uri": str(n)} for p, n in g.namespaces() if p]

    return {
        "total_triples": len(g),
        "object_properties": len(obj),
        "data_properties": len(data),
        "annotation_properties": len(ann),
        "namespaces": ns_list,
    }


# ── Helpers ─────────────────────────────────────────────────────────────────

def get_queries_for_case(case_title: str) -> Dict[str, str]:
    """Return the query map for a specific case, falling back to Talos general presets."""
    real = _CASE_ALIASES.get(case_title, case_title)
    return CASE_QUERIES.get(real, CASE_QUERIES.get("Talos General SPARQL Presets", {}))
