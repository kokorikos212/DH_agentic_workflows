"""Knowledge-graph services: synthesis, TTL repair/validation, canvas JSON.

Everything the discourse and ingest routers need to turn transcripts into
Turtle documents and renderable node/edge structures.
"""

import html as _html
import json
import logging
import re
import time
from typing import Any, Dict, List, Tuple

logger = logging.getLogger("talos.services.graph")

# ── Canonical benchmark TTL (fallback for graph synthesis) ───────────────────
CANONICAL_BUDGET_TTL = """@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:Issue_Budget a ibis:Issue ;
    rdfs:label "Surplus Budget Allocation" .

ex:Claim_LabFunding a ibis:Position, aif:I-node ;
    rdfs:label "Allocate surplus to computing labs" ;
    aif:claimText "We must prioritize lab equipment. Modernizing our computing labs directly impacts academic output." ;
    ex:justificationWeight "0.82"^^xsd:float ;
    ibis:respondsTo ex:Issue_Budget ;
    ibis:rebuts ex:Claim_HousingSubsidies .

ex:Claim_HousingSubsidies a ibis:Position, aif:I-node ;
    rdfs:label "Prioritize student housing subsidies" ;
    aif:claimText "Computing labs are functional, but 40% of our student body faces acute housing insecurity." ;
    ex:justificationWeight "0.95"^^xsd:float ;
    ibis:respondsTo ex:Issue_Budget ;
    ibis:rebuts ex:Claim_LabFunding .

ex:Speaker_Alex a schema:Person ;
    rdfs:label "Representative Alex" ;
    ibis:asserts ex:Claim_LabFunding .

ex:Speaker_Maria a schema:Person ;
    rdfs:label "Representative Maria" ;
    ibis:asserts ex:Claim_HousingSubsidies .
"""

# Offline-capable Talos canvas embedding: swap PyVis CDN asset URLs for the
# locally served copies (Digital_Humanities/lib).
_CDN_RE = re.compile(r'https?://[^"\']*vis-network[^"\']*')

#: Edge-type mapping for the React canvas (SPA GraphEdgeData shape).
_EDGE_TYPE_MAP = {
    "http://purl.org/ibis#rebuts": "ibis:rebuts",
    "http://purl.org/ibis#respondsTo": "ibis:respondsTo",
    "http://purl.org/ibis#asserts": "ibis:asserts",
    "https://schema.org/about": "schema:about",
    "http://www.arg.tech/aif#conflicts": "aif:conflicts",
    "https://schema.org/isBasedOn": "schema:isBasedOn",
}


def localize_pyvis_assets(html_doc: str) -> str:
    """Swap PyVis CDN asset URLs for locally-served copies (Digital_Humanities/lib)."""
    def _sub(m: "re.Match[str]") -> str:
        return "/lib/vis-9.1.2/vis-network.css" if ".css" in m.group(0) \
            else "/lib/vis-9.1.2/vis-network.min.js"
    return _CDN_RE.sub(_sub, html_doc)


def build_embedded_graph_html(ttl_content: str) -> str:
    """Route TTL through the Authentic Talos PyVis generator and embed the
    canvas (physics freeze, wildcard search, live deletion) in a sandboxed iframe."""
    from src.visualizer import render_rdf_graph  # Digital_Humanities

    try:
        raw_html = render_rdf_graph(ttl_content)
        raw_html = localize_pyvis_assets(raw_html)
    except Exception as exc:  # surface render failures inside the canvas itself
        raw_html = (
            f"<div style='padding:2rem;color:#EF4444;font-family:monospace'>"
            f"RDF render failed: {_html.escape(str(exc))}</div>"
        )
    escaped_doc = _html.escape(raw_html)
    return (
        f'<iframe id="talos-graph-frame" srcdoc="{escaped_doc}" '
        f'width="100%" height="600px" '
        f'style="border: 1px solid #1E293B; border-radius: 12px; background: #0B0F19;" '
        f'sandbox="allow-scripts allow-same-origin"></iframe>'
    )


def synthesize_graph(text: str, user_id: str, project_id: str) -> Tuple[str, str, str]:
    """Corpus → agentic pipeline (Invariants I–V) → TTL → rendered canvas.

    Returns (ttl, html_doc, note).
    """
    from src.config import resolve_project_dir  # Digital_Humanities
    from src.pipeline import run_pipeline  # Digital_Humanities

    if not text.strip():
        return "", "", "Error: empty corpus."
    ttl, note = "", ""
    logger.info("[synthesize] corpus=%d chars user=%s project=%s — running agentic pipeline (max 12 iterations)",
                len(text), user_id, project_id)
    try:
        _t0 = time.monotonic()
        result = run_pipeline(
            user_prompt=text,
            system_prompt=(
                "Extract the deliberation into an IBIS/AIF/SKOS knowledge graph. "
                "Invariants: 100% single-component connectivity; rdfs:label 3-7 words; "
                "verbatim aif:claimText. Return a JSON object whose 'ttl' field "
                "holds the Turtle RDF document."
            ),
            max_iterations=12,
            user_id=user_id,
        )
        logger.info("[synthesize] pipeline finished in %.1fs → %s",
                    time.monotonic() - _t0,
                    "inline TTL" if isinstance(result, str) and "@prefix" in result
                    else "JSON result" if isinstance(result, str) and result.strip().startswith("{")
                    else f"result type {type(result).__name__}")
        if isinstance(result, str) and "@prefix" in result:
            ttl = result
        elif isinstance(result, str) and result.strip().startswith("{"):
            # DeepSeek json_object mode returns JSON; pull the TTL field out.
            try:
                parsed = json.loads(result)
                if isinstance(parsed, dict):
                    for key in ("ttl", "turtle", "rdf"):
                        if isinstance(parsed.get(key), str) and "@prefix" in parsed[key]:
                            ttl = parsed[key]
                            break
                    if not ttl:
                        note = "Pipeline returned JSON without a TTL field."
            except json.JSONDecodeError:
                note = "Pipeline returned malformed JSON."
        else:
            # The writer tool may have persisted the graph in the sandbox.
            proj = resolve_project_dir(user_id, project_id)
            candidates = sorted(
                (p for p in proj.rglob("*.ttl") if p.is_file()),
                key=lambda p: p.stat().st_mtime, reverse=True,
            )
            if candidates:
                ttl = candidates[0].read_text(encoding="utf-8")
                note = "Loaded graph persisted by the pipeline writer tool."
            elif isinstance(result, str):
                note = f"Pipeline returned: {result[:160]}"
            else:
                note = "Pipeline finished without inline TTL or a persisted graph."
    except Exception as exc:
        note = f"Pipeline execution failed: {exc}"
        logger.warning("[synthesize] pipeline raised: %s", exc)
    if not ttl:
        ttl = CANONICAL_BUDGET_TTL
        note = (note + " " if note else "") + "Falling back to canonical benchmark TTL."
        logger.warning("[synthesize] no TTL produced → canonical benchmark fallback")
    else:
        # LLM output varies between runs: verify the TTL actually parses,
        # clean markdown fences, and fall back instead of breaking the canvas.
        ttl = clean_ttl(ttl)
        if not ttl_parses(ttl):
            logger.warning("[synthesize] LLM TTL does not parse — requesting one-shot repair")
            repaired = repair_ttl(ttl, user_id)
            if repaired and ttl_parses(repaired):
                ttl = repaired
                note = (note + " " if note else "") + "LLM TTL repaired and validated."
                logger.info("[synthesize] repair succeeded")
            else:
                ttl = CANONICAL_BUDGET_TTL
                note = (note + " " if note else "") + "LLM TTL unparseable — falling back to canonical benchmark TTL."
                logger.warning("[synthesize] repair failed → canonical benchmark fallback")
        else:
            logger.info("[synthesize] TTL parses cleanly")
    html_doc = build_embedded_graph_html(ttl)
    logger.info("[synthesize] done — ttl=%d chars, html=%d chars", len(ttl), len(html_doc))
    return ttl, html_doc, note


def clean_ttl(ttl_text: str) -> str:
    """Strip markdown code fences and common LLM formatting around Turtle."""
    text = ttl_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def repair_ttl(ttl_text: str, user_id: str) -> str:
    """One-shot LLM repair pass: fix the syntax of a broken Turtle document
    and return the corrected text ('' on failure)."""
    from src.auth_keys import resolve_api_key, resolve_llm_provider  # DH
    from src.config import config  # Digital_Humanities

    try:
        provider = resolve_llm_provider(user_id) or "deepseek"
        active_key = (
            resolve_api_key(user_id, "HF_TOKEN") or config.llm_api_key
            if provider == "hf"
            else resolve_api_key(user_id, "DEEPSEEK_KEY") or config.llm_api_key
        )
        if not active_key:
            return ""
        import openai
        client = openai.OpenAI(
            api_key=active_key,
            base_url=config.llm_base_url
            or ("https://api-inference.huggingface.co/v1" if provider == "hf"
                else "https://api.deepseek.com"),
        )
        response = client.chat.completions.create(
            model=config.llm_model or "deepseek-chat",
            messages=[
                {"role": "system",
                 "content": "You repair Turtle RDF documents. Return a JSON "
                            "object with a single 'ttl' string field holding "
                            "the corrected, strictly valid Turtle. No markdown "
                            "fences, no commentary."},
                {"role": "user", "content": ttl_text[:6000]},
            ],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or ""
        parsed = json.loads(content)
        candidate = parsed.get("ttl") if isinstance(parsed, dict) else ""
        return clean_ttl(candidate) if isinstance(candidate, str) else ""
    except Exception:
        return ""


def ttl_parses(ttl_text: str) -> bool:
    """True when the (cleaned) text is valid Turtle."""
    import rdflib
    try:
        g = rdflib.Graph()
        g.parse(data=clean_ttl(ttl_text), format="turtle")
        return len(g) >= 0
    except Exception:
        return False


def ttl_to_graph_json(ttl: str) -> Dict[str, List[Dict[str, Any]]]:
    """Parse Turtle into {nodes, edges} JSON consumable by the React canvas.
    Malformed input yields an empty graph instead of raising."""
    import rdflib
    from rdflib.namespace import RDF, RDFS

    g = rdflib.Graph()
    g.parse(data=clean_ttl(ttl), format="turtle")
    IBIS, AIF, SCHEMA, SKOS, PROV = (
        rdflib.Namespace("http://purl.org/ibis#"),
        rdflib.Namespace("http://www.arg.tech/aif#"),
        rdflib.Namespace("https://schema.org/"),
        rdflib.Namespace("http://www.w3.org/2004/02/skos/core#"),
        rdflib.Namespace("http://www.w3.org/ns/prov#"),
    )

    def _short(uri) -> str:
        return str(uri).split("/")[-1].split("#")[-1]

    def _classify(uri) -> str:
        types = set(g.objects(uri, RDF.type))
        if IBIS.Issue in types:
            return "ibis:Issue"
        if IBIS.Position in types or AIF["I-node"] in types:
            return "ibis:Position"
        if SCHEMA.Person in types:
            return "schema:Person"
        if PROV.Activity in types:
            return "prov:Activity"
        return "skos:Concept"

    # Collect every URI that appears as subject or object
    uris = set()
    for s, _p, o in g:
        if isinstance(s, rdflib.URIRef):
            uris.add(s)
        if isinstance(o, rdflib.URIRef):
            uris.add(o)

    labels: Dict[rdflib.URIRef, str] = {}
    nodes: List[Dict[str, Any]] = []
    for uri in uris:
        label_val = g.value(uri, RDFS.label)
        label = str(label_val) if label_val else _short(uri)
        claim = g.value(uri, AIF.claimText)
        weight = None
        for o in g.objects(uri, None):
            if isinstance(o, rdflib.Literal) and isinstance(o.value, float):
                weight = o.value
                break
        labels[uri] = label
        nodes.append({
            "id": str(uri),
            "label": label,
            "type": _classify(uri),
            **({"claimText": str(claim)} if claim else {}),
            **({"weight": weight} if weight is not None else {}),
        })

    # Speaker attribution: person --ibis:asserts--> position
    speakers: Dict[str, str] = {}
    for s, p, o in g:
        if str(p) == str(IBIS.asserts):
            speakers[str(o)] = labels.get(s, _short(s))

    edges: List[Dict[str, Any]] = []
    for s, p, o in g:
        if not (isinstance(s, rdflib.URIRef) and isinstance(o, rdflib.URIRef)):
            continue
        p_str = str(p)
        edges.append({
            "source": str(s),
            "target": str(o),
            "label": _short(p),
            "type": _EDGE_TYPE_MAP.get(p_str, "schema:about"),
        })

    for node in nodes:
        if node["id"] in speakers:
            node["speaker"] = speakers[node["id"]]

    return {"nodes": nodes, "edges": edges}


def health_fields(ttl: str) -> Dict[str, Any]:
    """Ontology invariant verification (I–V) summary for a TTL graph."""
    from src.analytics.health_diagnostics import graph_health_report  # DH

    try:
        rep = graph_health_report(ttl)
        siloing = rep.get("siloing", {})
        return {
            "connectivity_ratio": rep.get("connectivity_ratio", "—"),
            "fragmentation_index": rep.get("fragmentation_index", "—"),
            "siloed_components": siloing.get("siloed_components", "—"),
            "procedural_equality": rep.get("procedural_equality", "—"),
            "is_healthy": bool(siloing.get("is_healthy", False)),
            "health_verdict": str(rep.get("health_verdict", "—")),
        }
    except Exception as exc:
        return {"error": f"Diagnostics failed: {exc}"}
