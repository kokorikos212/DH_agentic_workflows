"""Turning a Turtle document into something a human can look at.

A graph the reader cannot see is not an argument. This module owns the three
serializations the Studio offers, all from the same parsed document:

:func:`ttl_to_graph_json`
    The **React canvas** path. Emits ``{nodes, edges}`` matching the
    ``GraphNodeData`` / ``GraphEdgeData`` interfaces in ``frontend/src/api.ts``.
    Served inline on ``POST /api/synthesize_graph``.

:func:`build_embedded_graph_html`
    The **embedded viewer** path. Routes the document through
    Digital_Humanities' PyVis generator, rewrites its CDN asset URLs to the
    locally served copies under ``/lib`` (the studio must render offline),
    and wraps the result in a sandboxed ``<iframe srcdoc>``.

:func:`render_pyvis_html`
    The **standalone document** path. A self-contained Vis.js page with its
    own search / reset / physics-freeze / delete controls, built by
    :class:`GraphBuilder`. Useful for export and for debugging without the SPA.

Color is vocabulary
-------------------
Node colour is decided by ``rdf:type`` through :data:`TALOS_TYPE_COLORS`, so
a reader can tell an Issue from a Position from a Person at a glance. The
palette is part of the product's visual language:

=======================  ==============
``ibis:Issue``           Gold #F59E0B
``ibis:Position``        Emerald #10B981
``skos:Concept``         Purple #8B5CF6
``schema:Person``        Sky #0EA5E9
``schema:Organization``  Teal #14B8A6
``prov:Activity``        Sky #0EA5E9
``ibis:rebuts``          Crimson #EF4444
``aif:supports``         Emerald #10B981
``ibis:endorses``        Emerald #10B981
=======================  ==============

Invariant IV lives here too: :meth:`GraphBuilder.abstract_label` truncates a
label past seven words and the verbatim wording is preserved in the hover
tooltip (``aif:claimText``), so the summary on the canvas and the evidence
behind it never have to compete for the same space.
"""

from __future__ import annotations

import html as _html
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .ontology import (
    AIF,
    EX,
    IBIS,
    RDF,
    RDFS,
    SCHEMA,
    node_type,
    short_name,
)

# ── Authentic Namespace Color Palette ──────────────────────────────────────────
TALOS_TYPE_COLORS: Dict[str, str] = {
    # IBIS & Argumentation
    "ibis:Issue": "#F59E0B",
    "http://purl.org/ibis#Issue": "#F59E0B",
    "Issue": "#F59E0B",

    "ibis:Position": "#10B981",
    "http://purl.org/ibis#Position": "#10B981",
    "aif:I-node": "#10B981",
    "http://www.arg.tech/aif#I-node": "#10B981",
    "Position": "#10B981",
    "Claim": "#10B981",

    # Concept & Hub Nodes
    "skos:Concept": "#8B5CF6",
    "http://www.w3.org/2004/02/skos/core#Concept": "#8B5CF6",
    "Concept": "#8B5CF6",

    # People & Reified Activities
    "schema:Person": "#0EA5E9",
    "https://schema.org/Person": "#0EA5E9",
    "http://schema.org/Person": "#0EA5E9",
    "Person": "#0EA5E9",
    "Speaker": "#0EA5E9",
    "prov:Activity": "#0EA5E9",
    "http://www.w3.org/ns/prov#Activity": "#0EA5E9",
    "Activity": "#0EA5E9",

    # Evidence, Speech Acts & Policy Instruments
    "ex:SpeechAct": "#38BDF8",
    "ex:Evidence": "#6366F1",
    "ex:PolicyInstrument": "#F472B6",
    "ex:Resource": "#94A3B8",

    # Collective Actors
    "schema:Organization": "#14B8A6",
    "https://schema.org/Organization": "#14B8A6",
    "http://schema.org/Organization": "#14B8A6",
    "Organization": "#14B8A6",
}

TALOS_EDGE_COLORS: Dict[str, str] = {
    "ibis:rebuts": "#EF4444",
    "http://purl.org/ibis#rebuts": "#EF4444",
    "rebuts": "#EF4444",
    "aif:conflicts": "#EF4444",
    "http://www.arg.tech/aif#conflicts": "#EF4444",
    "conflicts": "#EF4444",

    "aif:supports": "#10B981",
    "http://www.arg.tech/aif#supports": "#10B981",
    "ibis:endorses": "#10B981",
    "http://purl.org/ibis#endorses": "#10B981",
    "endorses": "#10B981",

    "ibis:respondsTo": "#3B82F6",
    "http://purl.org/ibis#respondsTo": "#3B82F6",
    "ibis:reframes": "#F59E0B",

    "ibis:asserts": "#0EA5E9",
    "http://purl.org/ibis#asserts": "#0EA5E9",

    "schema:about": "#8B5CF6",
    "schema:isBasedOn": "#6366F1",
    "prov:wasAssociatedWith": "#0EA5E9",
}


class GraphBuilder:
    """Authentic Talos RDF Network Builder with interactive Vis.js canvas."""

    def __init__(self, output_dir: Optional[str | Path] = None):
        self.output_dir = Path(output_dir or "./output/graphs")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def abstract_label(label: str, max_words: int = 7) -> str:
        """Enforces Invariant IV: concise 3–7 word summary label on nodes."""
        if not label:
            return "Untitled Node"
        words = label.strip().split()
        if len(words) > max_words:
            return " ".join(words[:max_words]) + "…"
        return label

    def build_graph(
        self,
        entities: List[Dict[str, Any]],
        relations: List[Dict[str, Any]],
        title: str = "Discourse Knowledge Graph",
        height: str = "650px",
    ) -> str:
        """Generate a standalone interactive Vis.js HTML document with physics
        controls, wildcard search, reset, node deletion, and HUD bridging.
        """
        vis_nodes = []
        vis_edges = []

        for ent in entities:
            raw_id = ent.get("id", ent.get("label", str(time.time())))
            raw_label = ent.get("label", raw_id)
            etype = ent.get("rdf_type", ent.get("entity_type", "ex:Concept"))

            color = TALOS_TYPE_COLORS.get(etype, "#0EA5E9")
            # Invariant IV: 3-7 word concise label
            short_label = self.abstract_label(raw_label, max_words=7)

            # Rich hover tooltip displaying verbatim text if present
            tooltip_parts = [f"<b>{_html.escape(raw_label)}</b>", f"<i>Type: {_html.escape(etype)}</i>"]
            claim_text = ent.get("claimText") or ent.get("properties", {}).get("aif:claimText")
            if claim_text:
                tooltip_parts.append(f"<br/><b>aif:claimText:</b> {_html.escape(str(claim_text))}")
            speaker = ent.get("speaker") or ent.get("properties", {}).get("schema:speaker")
            if speaker:
                tooltip_parts.append(f"<br/><b>Speaker:</b> {_html.escape(str(speaker))}")
            weight = ent.get("weight") or ent.get("properties", {}).get("ex:justificationWeight")
            if weight is not None:
                tooltip_parts.append(f"<br/><b>Justification (Jc):</b> {weight}")

            vis_nodes.append({
                "id": str(raw_id),
                "label": short_label,
                "title": "".join(tooltip_parts),
                "color": {
                    "background": color,
                    "border": "#FFFFFF",
                    "highlight": {"background": color, "border": "#FFFFFF"}
                },
                "shape": "box" if "Issue" in etype else "dot",
                "size": 25 if "Issue" in etype else 20,
                "font": {"color": "#FFFFFF", "size": 13, "face": "Inter, sans-serif"},
                "borderWidth": 2,
                "claimText": claim_text or "",
                "speaker": speaker or "",
                "weight": weight,
                "rdf_type": etype
            })

        for rel in relations:
            subj = rel.get("subject", "")
            obj = rel.get("object", rel.get("obj", ""))
            pred = rel.get("predicate", "relatedTo")
            if not subj or not obj:
                continue

            color = TALOS_EDGE_COLORS.get(pred, "#64748B")
            is_rebuttal = "rebuts" in pred or "conflicts" in pred

            pred_short = pred.split(":")[-1] if ":" in pred else pred
            vis_edges.append({
                "from": str(subj),
                "to": str(obj),
                "label": pred_short,
                "color": {"color": color, "highlight": color},
                "arrows": {"to": {"enabled": True, "scaleFactor": 0.8}},
                "width": 2.5 if is_rebuttal else 1.5,
                "font": {"color": "#CBD5E1", "size": 10, "align": "middle", "strokeWidth": 0}
            })

        html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
  <style>
    * {{ box-sizing: border-box; }}
    body, html {{ margin: 0; padding: 0; width: 100%; height: 100%; background: #0B0F19; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; overflow: hidden; }}
    #talos-controls {{
      position: absolute; top: 12px; left: 12px; z-index: 10;
      display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
      background: rgba(15, 23, 42, 0.85); backdrop-filter: blur(8px);
      padding: 8px 12px; border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 8px;
    }}
    #nodeSearch {{
      background: #020617; color: #F8FAFC; border: 1px solid #334155;
      padding: 6px 10px; border-radius: 6px; font-size: 12px; width: 180px; outline: none;
    }}
    #nodeSearch:focus {{ border-color: #3B82F6; box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.2); }}
    .ctrl-btn {{
      padding: 6px 12px; font-size: 12px; font-weight: 500; border: none; border-radius: 6px;
      cursor: pointer; transition: all 0.15s ease; color: #FFF;
    }}
    .btn-search {{ background: #2563EB; }}
    .btn-search:hover {{ background: #1D4ED8; }}
    .btn-reset {{ background: #475569; }}
    .btn-reset:hover {{ background: #334155; }}
    .btn-freeze {{ background: #D97706; }}
    .btn-freeze.active {{ background: #DC2626; }}
    .btn-delete {{ background: #DC2626; }}
    .btn-delete:hover {{ background: #B91C1C; }}
    #network-viewport {{ width: 100%; height: 100%; }}
    #legend {{
      position: absolute; bottom: 12px; left: 12px; z-index: 10;
      background: rgba(15, 23, 42, 0.85); backdrop-filter: blur(8px);
      border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 8px;
      padding: 6px 10px; display: flex; gap: 12px; font-size: 11px; color: #94A3B8; font-family: monospace;
    }}
    .legend-item {{ display: flex; align-items: center; gap: 5px; }}
    .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
  </style>
</head>
<body>
  <div id="talos-controls">
    <input type="text" id="nodeSearch" placeholder="Search nodes (*)..." />
    <button class="ctrl-btn btn-search" onclick="searchNode()">Search</button>
    <button class="ctrl-btn btn-reset" onclick="resetView()">Reset</button>
    <button class="ctrl-btn btn-freeze" id="freezeBtn" onclick="togglePhysics()">Freeze (OFF)</button>
    <button class="ctrl-btn btn-delete" onclick="deleteNode()">Delete Node</button>
  </div>

  <div id="legend">
    <div class="legend-item"><span class="dot" style="background:#F59E0B"></span> ibis:Issue</div>
    <div class="legend-item"><span class="dot" style="background:#10B981"></span> ibis:Position / AIF</div>
    <div class="legend-item"><span class="dot" style="background:#0EA5E9"></span> schema:Person</div>
    <div class="legend-item"><span class="dot" style="background:#14B8A6"></span> schema:Organization</div>
    <div class="legend-item"><span class="dot" style="background:#8B5CF6"></span> skos:Concept</div>
    <div class="legend-item"><span style="color:#EF4444;font-weight:bold;">&#8594;</span> ibis:rebuts</div>
  </div>

  <div id="network-viewport"></div>

  <script type="text/javascript">
    const nodes = new vis.DataSet({json.dumps(vis_nodes)});
    const edges = new vis.DataSet({json.dumps(vis_edges)});
    const container = document.getElementById('network-viewport');

    const data = {{ nodes: nodes, edges: edges }};
    const options = {{
      physics: {{
        enabled: true,
        solver: 'forceAtlas2Based',
        forceAtlas2Based: {{
          gravitationalConstant: -70,
          centralGravity: 0.012,
          springLength: 150,
          springConstant: 0.06,
          damping: 0.88
        }},
        stabilization: {{ iterations: 120 }}
      }},
      interaction: {{
        hover: true,
        tooltipDelay: 100,
        navigationButtons: true,
        keyboard: true
      }},
      nodes: {{
        shadow: {{ enabled: true, color: 'rgba(0,0,0,0.5)', size: 10 }}
      }}
    }};

    const network = new vis.Network(container, data, options);
    let isPhysicsOn = true;

    function togglePhysics() {{
      isPhysicsOn = !isPhysicsOn;
      network.setOptions({{ physics: {{ enabled: isPhysicsOn }} }});
      const btn = document.getElementById('freezeBtn');
      if (isPhysicsOn) {{
        btn.textContent = 'Freeze (OFF)';
        btn.classList.remove('active');
      }} else {{
        btn.textContent = 'Freeze (ON)';
        btn.classList.add('active');
      }}
    }}

    function searchNode() {{
      const q = document.getElementById('nodeSearch').value.trim();
      if (!q) return;
      const regex = new RegExp(q.replace(/\\*/g, '.*'), 'i');
      const matchedIds = [];
      nodes.forEach(n => {{
        if (regex.test(n.label) || regex.test(n.id)) {{
          matchedIds.push(n.id);
        }}
      }});
      if (matchedIds.length > 0) {{
        network.selectNodes(matchedIds);
        network.fit({{ nodes: matchedIds, animation: true }});
      }} else {{
        alert('No nodes matching "' + q + '" found.');
      }}
    }}

    function resetView() {{
      network.fit({{ animation: true }});
    }}

    function deleteNode() {{
      const sel = network.getSelectedNodes();
      if (!sel || sel.length === 0) {{
        alert('Please click on a node to select it first.');
        return;
      }}
      if (confirm('Delete node ' + sel[0] + ' and connected edges?')) {{
        nodes.remove(sel[0]);
      }}
    }}

    // Slide-over HUD communication: post message to parent window on select
    network.on('selectNode', function(params) {{
      if (params.nodes.length > 0) {{
        const node = nodes.get(params.nodes[0]);
        if (node && window.parent) {{
          window.parent.postMessage({{
            type: 'TALOS_NODE_SELECTED',
            node: node
          }}, '*');
        }}
      }}
    }});
  </script>
</body>
</html>
"""
        return html_template

    def generate_semantic_graph(
        self,
        entities: List[Dict[str, Any]],
        relations: List[Dict[str, Any]],
        title: str = "Discourse Knowledge Graph",
    ) -> Dict[str, Any]:
        """Produce and save PyVis HTML network."""
        html_code = self.build_graph(entities, relations, title=title)
        out_file = self.output_dir / f"talos_graph_{int(time.time())}.html"
        out_file.write_text(html_code, encoding="utf-8")
        return {
            "html": html_code,
            "saved_at": str(out_file),
            "node_count": len(entities),
            "edge_count": len(relations)
        }


#: The benchmark debate, in node/edge form. Rendered whenever there is no
#: document to render — an empty corpus, or Turtle so broken that rdflib
#: refuses it. It mirrors ``builder.CANONICAL_BUDGET_TTL`` and exists so a
#: failure produces a legible canvas instead of a blank one.
_FALLBACK_ENTITIES: List[Dict[str, Any]] = [
    {"id": "ex:Issue_Budget", "label": "Surplus Budget Allocation", "rdf_type": "ibis:Issue"},
    {"id": "ex:Claim_LabFunding", "label": "Allocate surplus to computing labs", "rdf_type": "ibis:Position", "claimText": "We must prioritize lab equipment. Modernizing our computing labs directly impacts academic output.", "speaker": "Representative Alex", "weight": 0.82},
    {"id": "ex:Claim_HousingSubsidies", "label": "Prioritize student housing subsidies", "rdf_type": "ibis:Position", "claimText": "Computing labs are functional, but 40% of our student body faces acute housing insecurity.", "speaker": "Representative Maria", "weight": 0.95},
    {"id": "ex:Speaker_Alex", "label": "Representative Alex", "rdf_type": "schema:Person"},
    {"id": "ex:Speaker_Maria", "label": "Representative Maria", "rdf_type": "schema:Person"},
    {"id": "ex:Concept_ResearchRankings", "label": "Global Research Rankings", "rdf_type": "skos:Concept"},
]

_FALLBACK_RELATIONS: List[Dict[str, Any]] = [
    {"subject": "ex:Claim_LabFunding", "predicate": "ibis:respondsTo", "object": "ex:Issue_Budget"},
    {"subject": "ex:Claim_HousingSubsidies", "predicate": "ibis:respondsTo", "object": "ex:Issue_Budget"},
    {"subject": "ex:Claim_HousingSubsidies", "predicate": "ibis:rebuts", "object": "ex:Claim_LabFunding"},
    {"subject": "ex:Claim_LabFunding", "predicate": "aif:conflicts", "object": "ex:Claim_HousingSubsidies"},
    {"subject": "ex:Speaker_Alex", "predicate": "ibis:asserts", "object": "ex:Claim_LabFunding"},
    {"subject": "ex:Speaker_Maria", "predicate": "ibis:asserts", "object": "ex:Claim_HousingSubsidies"},
    {"subject": "ex:Claim_LabFunding", "predicate": "schema:about", "object": "ex:Concept_ResearchRankings"},
]


def render_pyvis_html(ttl_string: str) -> str:
    """Render Turtle into a standalone Vis.js HTML document.

    Parses the document and maps it to the studio's canvas vocabulary, then
    delegates layout and interactivity to :class:`GraphBuilder`.

    Predicates are matched by **exact IRI**, not by substring. The previous
    ``"type" in predicate`` test also matched ``…/prototype`` and
    ``…/label``-like neighbours, silently mistyping nodes; comparing against
    ``rdf:type`` / ``rdfs:label`` cannot.
    """
    builder = GraphBuilder()

    if not ttl_string or not ttl_string.strip():
        return builder.build_graph(_FALLBACK_ENTITIES, _FALLBACK_RELATIONS)

    try:
        import rdflib

        graph = rdflib.Graph()
        graph.parse(data=ttl_string, format="turtle")

        entities: Dict[str, Dict[str, Any]] = {}
        relations: List[Dict[str, Any]] = []

        def _entity(uri) -> Dict[str, Any]:
            return entities.setdefault(
                str(uri), {"id": str(uri), "label": short_name(uri)})

        for subject, predicate, obj in graph:
            if predicate == RDF.type:
                _entity(subject)["rdf_type"] = node_type(graph, subject)
            elif predicate == RDFS.label:
                _entity(subject)["label"] = str(obj)
            elif predicate == AIF.claimText:
                _entity(subject)["claimText"] = str(obj)
            elif predicate == EX.justificationWeight:
                try:
                    _entity(subject)["weight"] = float(obj)
                except (TypeError, ValueError):
                    pass
            elif isinstance(obj, rdflib.URIRef):
                relations.append({"subject": str(subject),
                                  "predicate": short_name(predicate),
                                  "object": str(obj)})

        return builder.build_graph(list(entities.values()), relations)
    except Exception:
        # Malformed Turtle (or a missing rdflib): fall back to the benchmark
        # debate rather than returning an empty page.
        return builder.build_graph(_FALLBACK_ENTITIES, _FALLBACK_RELATIONS)


# ═══════════════════════════════════════════════════════════════════════════════
# React canvas JSON — the {nodes, edges} shape frontend/src/api.ts declares
# ═══════════════════════════════════════════════════════════════════════════════

#: Predicate IRI → the ``GraphEdgeData.type`` union the React canvas switches
#: on. Anything unmapped becomes ``schema:about`` — the canvas needs *a* type
#: to pick an edge style, and "about" is the generic relation.
_EDGE_TYPE_MAP = {
    str(IBIS.rebuts): "ibis:rebuts",
    str(IBIS.respondsTo): "ibis:respondsTo",
    str(IBIS.asserts): "ibis:asserts",
    str(IBIS.endorses): "ibis:endorses",
    str(AIF.supports): "aif:supports",
    str(SCHEMA.about): "schema:about",
    str(AIF.conflicts): "aif:conflicts",
    str(SCHEMA.isBasedOn): "schema:isBasedOn",
}


def ttl_to_graph_json(ttl: str) -> Dict[str, List[Dict[str, Any]]]:
    """Parse Turtle into the ``{nodes, edges}`` JSON the React canvas consumes.

    Every URI that appears as a subject or object becomes a node, labelled by
    its ``rdfs:label`` and falling back to its local name. Speaker attribution
    is resolved here rather than in the browser: ``person ibis:asserts claim``
    becomes a ``speaker`` field on the claim, because the canvas draws one
    node per claim and has nowhere to put the person.

    Raises
    ------
    rdflib.plugins.parsers.notation3.BadSyntax
        On malformed Turtle. This is deliberate — the callers
        (``routers/discourse.py``, ``routers/ingest.py``,
        ``core/ingestion/service.py``) each catch it and fall back to an empty
        graph, and a silent empty result here would hide real parse failures
        behind a rendered blank canvas.
    """
    import rdflib

    graph = rdflib.Graph()
    graph.parse(data=ttl, format="turtle")

    uris = set()
    for subject, predicate, obj in graph:
        # rdf:type objects are class IRIs (ibis:Position, aif:I-node, …), not
        # propositions. Rendering them as nodes and `type` edges turns the
        # vocabulary into canvas clutter; the type lives on each node instead.
        if predicate == RDF.type:
            continue
        if isinstance(subject, rdflib.URIRef):
            uris.add(subject)
        if isinstance(obj, rdflib.URIRef):
            uris.add(obj)

    labels: Dict[Any, str] = {}
    nodes: List[Dict[str, Any]] = []
    for uri in uris:
        label_value = graph.value(uri, RDFS.label)
        label = str(label_value) if label_value else short_name(uri)
        claim = graph.value(uri, AIF.claimText)
        weight = None
        for obj in graph.objects(uri, None):
            if isinstance(obj, rdflib.Literal) and isinstance(obj.value, float):
                weight = obj.value
                break
        labels[uri] = label
        nodes.append({
            "id": str(uri),
            "label": label,
            "type": node_type(graph, uri),
            **({"claimText": str(claim)} if claim else {}),
            **({"weight": weight} if weight is not None else {}),
        })

    # person --ibis:asserts--> position
    speakers: Dict[str, str] = {}
    for subject, predicate, obj in graph:
        if predicate == IBIS.asserts:
            speakers[str(obj)] = labels.get(subject, short_name(subject))

    edges: List[Dict[str, Any]] = []
    for subject, predicate, obj in graph:
        if predicate == RDF.type:
            continue
        if not (isinstance(subject, rdflib.URIRef)
                and isinstance(obj, rdflib.URIRef)):
            continue
        edges.append({
            "source": str(subject),
            "target": str(obj),
            "label": short_name(predicate),
            "type": _EDGE_TYPE_MAP.get(str(predicate), "schema:about"),
        })

    for node in nodes:
        if node["id"] in speakers:
            node["speaker"] = speakers[node["id"]]

    return {"nodes": nodes, "edges": edges}


# ═══════════════════════════════════════════════════════════════════════════════
# Embedded PyVis viewer — Digital_Humanities' generator, served offline
# ═══════════════════════════════════════════════════════════════════════════════

#: PyVis writes its vis-network dependency as a CDN URL. The studio has to
#: render with no network access, so every such URL is rewritten to the
#: vendored copy that ``app.py`` serves from ``/lib``.
_CDN_RE = re.compile(r'https?://[^"\']*vis-network[^"\']*')


def localize_pyvis_assets(html_doc: str) -> str:
    """Swap PyVis CDN asset URLs for locally-served copies under ``/lib``."""
    def _sub(match: "re.Match[str]") -> str:
        return "/lib/vis-9.1.2/vis-network.css" if ".css" in match.group(0) \
            else "/lib/vis-9.1.2/vis-network.min.js"
    return _CDN_RE.sub(_sub, html_doc)


def build_embedded_graph_html(ttl_content: str) -> str:
    """Render the document through Digital_Humanities' PyVis generator.

    Returns an ``<iframe srcdoc>`` wrapper: the generator emits a full HTML
    document, and an iframe is what lets it own its own styles and scripts
    inside the React tree. The sandbox grants scripts (the canvas needs them)
    and same-origin (so the vendored ``/lib`` assets load).

    A render failure is reported *inside* the canvas rather than raised, so a
    broken graph shows an error message where the picture would be.
    """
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
