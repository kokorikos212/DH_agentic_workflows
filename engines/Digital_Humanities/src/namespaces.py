r"""
Central namespace configuration — single source of truth for RDF prefixes.

Both the TTL serializer (:mod:`src.tools.triples`) and the SPARQL query
suite (:mod:`src.queries`) MUST resolve prefixes from this module so that
generated graphs and query templates can never drift apart.

The ``ex``, ``ibis``, and ``aif`` prefixes resolve to the canonical public
namespaces used across the Talos codebase, precomputed assets, and test
suite.  A deployment targeting a custom domain may override the values
here **in one place** — no other file needs editing.

.. code-block:: python

    from src.namespaces import NAMESPACES, sparql_prefixes

    NAMESPACES["ex"]       # → "http://example.org/ontology/"
    sparql_prefixes()      # → "PREFIX ex: ..." block for SPARQL strings
"""

from __future__ import annotations

from typing import Dict

# ── Canonical prefix → namespace-URI registry ────────────────────────────────

NAMESPACES: Dict[str, str] = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "ex": "http://example.org/ontology/",
    "ibis": "http://purl.org/ibis#",
    "aif": "http://www.arg.tech/aif#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "prov": "http://www.w3.org/ns/prov#",
    "schema": "https://schema.org/",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "convokit": "http://convokit.cornell.edu/ontology/",
    "nif": "http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#",
}


def sparql_prefixes(prefixes: tuple[str, ...] = ()) -> str:
    r"""Return a SPARQL ``PREFIX`` declaration block for the given prefixes.

    Parameters
    ----------
    prefixes:
        Prefixes to include, in order.  Empty tuple → all registered
        prefixes, alphabetically sorted.

    Returns
    -------
    str
        A multi-line ``PREFIX x: <uri>`` block usable inside any SPARQL
        query string.

    Examples
    --------
    >>> sparql_prefixes(("ex", "ibis"))
    'PREFIX ex:   <http://example.org/ontology/>\\nPREFIX ibis: <http://purl.org/ibis#>\\n'
    """
    if not prefixes:
        prefixes = tuple(sorted(NAMESPACES.keys()))
    lines = [f"PREFIX {p}: <{NAMESPACES[p]}>" for p in prefixes if p in NAMESPACES]
    return "\n".join(lines) + "\n" if lines else ""
