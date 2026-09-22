"""Invariant V — canonical URI normalization, and the drift it must catch.

Regression cover for a defect found by a live synthesis run rather than by the
suite: the LLM emitted ``@prefix aif: <https://www.arg.dundee.ac.uk/aif#>`` and
typed 20 nodes with it, while :data:`LEGACY_NAMESPACE_ALIASES` carried only the
``http://`` spelling of that host. ``str.startswith`` therefore missed every
one of them and Invariant V reported *"all IRIs canonical"* over a graph whose
claim nodes were all mis-typed — the exact silent split the invariant exists to
catch.

The fix derives each entry's ``http``/``https`` twin instead of relying on the
spellings someone thought to list, so these tests pin two things at once: that
drift is caught at either scheme, and that no *canonical* namespace is flagged
by its own twin (the twin of the legacy ``http://schema.org/`` is the canonical
``https://schema.org/``, so a naive scheme-insensitive match would fail every
correctly-written graph).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from app import talos_src  # noqa: E402,F401

from rdflib import URIRef  # noqa: E402

from talos_src.core.discourse_graph import (  # noqa: E402
    normalize_namespace,
    verify_invariants,
)
from talos_src.core.discourse_graph.ontology import (  # noqa: E402
    AIF,
    CANONICAL_NAMESPACES,
    IBIS,
    SCHEMA,
)


def _invariant(ttl: str, invariant_id: str) -> dict:
    report = verify_invariants(ttl)
    assert "error" not in report, report.get("error")
    return next(i for i in report["invariants"] if i["id"] == invariant_id)


_BODY = """\
@prefix ibis: <http://purl.org/ibis#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix ex: <http://example.org/debate/> .

ex:Issue_1 a ibis:Issue ;
    rdfs:label "Housing budget question" .

ex:Pos_A a ibis:Position, {claim_type} ;
    rdfs:label "Fund student housing" ;
    ibis:respondsTo ex:Issue_1 .
"""

#: The drifted document exactly as the live run produced it — the AIF prefix
#: bound to the Dundee host, at the scheme the alias table did not carry.
DRIFTED_TTL = (
    "@prefix aif: <https://www.arg.dundee.ac.uk/aif#> .\n"
    + _BODY.format(claim_type="aif:Claim")
)

CANONICAL_TTL = (
    "@prefix aif: <http://www.arg.tech/aif#> .\n"
    + _BODY.format(claim_type="aif:Claim")
)


# ── the regression ──────────────────────────────────────────────────────────

def test_dundee_aif_flagged_at_both_schemes():
    """Both spellings of the Dundee host normalize onto canonical AIF."""
    for scheme in ("http://", "https://"):
        uri = URIRef(f"{scheme}www.arg.dundee.ac.uk/aif#Claim")
        assert normalize_namespace(uri) == AIF.Claim


def test_invariant_v_fails_on_drifted_graph():
    """The live defect: a whole graph typed against the Dundee AIF namespace."""
    check = _invariant(DRIFTED_TTL, "V")
    assert check["passed"] is False
    assert any("dundee" in v for v in check["violations"]), check["violations"]


def test_invariant_v_passes_on_canonical_graph():
    """The same document with the canonical prefix must not be flagged."""
    check = _invariant(CANONICAL_TTL, "V")
    assert check["passed"] is True, check["violations"]


def test_violations_are_reported_per_uri_not_per_node():
    """One drifted IRI used as the type of many nodes is one violation.

    Invariant V is a URI-level check, so the count is distinct IRIs. Pinned
    because the live run typed 20 nodes with a single drifted URI and reported
    ``1 non-canonical IRI(s)`` — which reads like an undercount until you know
    the unit.
    """
    many = (
        "@prefix aif: <https://www.arg.dundee.ac.uk/aif#> .\n"
        "@prefix ibis: <http://purl.org/ibis#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        "@prefix ex: <http://example.org/debate/> .\n\n"
        + "\n".join(
            f'ex:Pos_{n} a ibis:Position, aif:Claim ;\n'
            f'    rdfs:label "Position number {n}" ;\n'
            f'    ibis:respondsTo ex:Issue_1 .'
            for n in range(20)
        )
        + '\n\nex:Issue_1 a ibis:Issue ;\n    rdfs:label "Housing budget question" .\n'
    )
    check = _invariant(many, "V")
    assert check["passed"] is False
    assert len(check["violations"]) == 1, check["violations"]


# ── the trap the fix had to avoid ───────────────────────────────────────────

@pytest.mark.parametrize("namespace", CANONICAL_NAMESPACES,
                         ids=lambda ns: str(ns))
def test_canonical_namespaces_are_never_flagged(namespace):
    """No canonical namespace may normalize to something else.

    ``http://schema.org/`` and ``https://schema.org/`` differ only by scheme,
    so a scheme-blind implementation would flag the canonical Schema.org as
    drift from the legacy entry and fail every valid graph.
    """
    assert normalize_namespace(URIRef(str(namespace))) is None
    assert normalize_namespace(URIRef(str(namespace) + "LocalName")) is None


def test_canonical_local_names_survive_normalization_intact():
    """The rewrite preserves the local name, including fragments."""
    assert normalize_namespace(URIRef("http://schema.org/Person")) == SCHEMA.Person
    assert (normalize_namespace(URIRef("https://www.arg.dundee.ac.uk/aif#I-node"))
            == AIF["I-node"])


@pytest.mark.parametrize("namespace", CANONICAL_NAMESPACES,
                         ids=lambda ns: str(ns))
def test_scheme_twin_of_a_canonical_namespace_is_drift(namespace):
    """The same vocabulary at the other scheme is a different IRI.

    Which is why :func:`_register_scheme_twins` derives both spellings: a
    correctly-written graph uses the canonical scheme, and anything at the
    other one is drift that would silently split the graph in two.
    """
    text = str(namespace)
    twin = ("https://" + text[len("http://"):] if text.startswith("http://")
            else "http://" + text[len("https://"):])
    assert normalize_namespace(URIRef(twin + "SomeTerm")) == URIRef(
        text + "SomeTerm")


def test_unrelated_namespaces_are_left_alone():
    """A namespace this module does not own is not this module's business."""
    assert normalize_namespace(URIRef("http://xmlns.com/foaf/0.1/Agent")) is None
    assert normalize_namespace(URIRef(str(IBIS) + "Issue")) is None
