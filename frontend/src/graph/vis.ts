// Shared Vis.js document generator for the discourse canvas and the
// agentic-workflow canvas. Both screens render the same node/edge shapes, so
// the iframe boilerplate (search, freeze, fullscreen, resize) lives here once.

export interface GraphNodeData {
  id: string;
  label: string;
  type: 'ibis:Issue' | 'ibis:Position' | 'schema:Person' | 'schema:Organization' | 'prov:Activity' | 'skos:Concept' | 'ex:SpeechAct' | 'ex:Evidence' | 'ex:PolicyInstrument' | 'ex:Resource' | 'talos:AgentNode';
  speaker?: string;
  claimText?: string;
  timestamp?: string;
  weight?: number;
  /** Obsidian workflow nodes: model id declared in frontmatter. */
  model?: string;
  /** Obsidian workflow nodes: full note body shown in the inspector. */
  systemPrompt?: string;
  /** Obsidian workflow nodes: pipeline recipe declared in frontmatter. */
  pipeline?: string;
  /** Override the type palette for this node (private-log stance colors). */
  color?: string;
}

export interface GraphEdgeData {
  source: string;
  target: string;
  label: string;
  type: 'ibis:rebuts' | 'ibis:respondsTo' | 'ibis:asserts' | 'schema:about' | 'aif:conflicts' | 'schema:isBasedOn' | 'ibis:endorses' | 'aif:supports' | 'talos:passesOutputTo' | 'talos:linkedTo';
  /** Override the predicate palette for this edge (private-log stances). */
  color?: string;
}

// ── Canonical Authentic Namespace Color Palette ──────────────────────────────
// ibis:Issue ➔ Gold/Yellow (#F59E0B)
// ibis:Position / aif:I-node ➔ Emerald Green (#10B981)
// ibis:rebuts / aif:conflicts ➔ Crimson Red (#EF4444)
// skos:Concept ➔ Purple (#8B5CF6)
// schema:Person / prov:Activity ➔ Sky Blue (#0EA5E9)
// schema:Organization ➔ Teal (#14B8A6)
// aif:supports / ibis:endorses ➔ Emerald Green (#10B981)
export const TYPE_COLOR_MAP: Record<string, string> = {
  'ibis:Issue': '#F59E0B',
  'ibis:Position': '#10B981',
  'schema:Person': '#0EA5E9',
  'schema:Organization': '#14B8A6',
  'prov:Activity': '#0EA5E9',
  'skos:Concept': '#8B5CF6',
  'ex:SpeechAct': '#38BDF8',
  'ex:Evidence': '#6366F1',
  'ex:PolicyInstrument': '#F472B6',
  'ex:Resource': '#94A3B8',
  // Obsidian workflow-vault agent nodes.
  'talos:AgentNode': '#A855F7'
};

export const EDGE_COLOR_MAP: Record<string, string> = {
  'ibis:rebuts': '#EF4444',
  'aif:conflicts': '#EF4444',
  'ibis:respondsTo': '#3B82F6',
  'ibis:asserts': '#0EA5E9',
  'schema:about': '#8B5CF6',
  'schema:isBasedOn': '#6366F1',
  'ibis:endorses': '#10B981',
  'aif:supports': '#10B981',
  // Workflow data-flow edge (agent A outputs to agent B).
  'talos:passesOutputTo': '#38BDF8',
  // Small-world neighbour link (undirected in meaning, drawn with an arrow
  // because Vis.js edges are directed).
  'talos:linkedTo': '#38BDF8'
};

// ── Invariant IV: 3-7 word concise label abstraction ──────────────────────────
export function abstractLabel(text: string, maxWords: number = 7): string {
  if (!text) return '';
  const words = text.trim().split(/\s+/);
  if (words.length > maxWords) {
    return words.slice(0, maxWords).join(' ') + '…';
  }
  return text;
}

// ── Generate Native PyVis / Vis.js HTML document ──────────────────────────────
// `messageType` names the selection event posted to the parent. Screen 4 passes
// TALOS_WORKFLOW_NODE_SELECTED so a click in the Workflow Studio cannot open
// Screen 3's discourse HUD; the default preserves the existing canvas contract.
function inlineJson(value: unknown): string {
  // The payload is inlined in a <script> body. Escaping `<` keeps a prompt or
  // label containing `</script>` from terminating that script element.
  return JSON.stringify(value).replace(/</g, '\\u003c');
}

export interface GraphLegendItem {
  color: string;
  label: string;
}

export function generatePyvisHtml(
  nodes: GraphNodeData[],
  edges: GraphEdgeData[],
  messageType: string = 'TALOS_NODE_SELECTED',
  readOnly: boolean = false,
  legend?: GraphLegendItem[]
): string {
  const visNodes = nodes.map(n => {
    const bg = n.color || TYPE_COLOR_MAP[n.type] || '#0EA5E9';
    const shortLabel = abstractLabel(n.label, 7);
    // Agent nodes read as pipeline stages, so they share the issue box.
    const isBox = n.type === 'ibis:Issue' || n.type === 'talos:AgentNode';

    return {
      id: n.id,
      label: shortLabel,
      shape: isBox ? 'box' : 'dot',
      size: isBox ? 24 : 18,
      color: {
        background: bg,
        border: '#FFFFFF',
        highlight: { background: bg, border: '#FFFFFF' }
      },
      font: { color: '#FFFFFF', size: 12, face: 'Inter, sans-serif' },
      borderWidth: 2,
      rawNode: n
    };
  });

  const visEdges = edges.map(e => {
    const isRebuttal = e.type === 'ibis:rebuts' || e.type === 'aif:conflicts';
    const color = e.color || EDGE_COLOR_MAP[e.type] || '#64748B';
    const shortPred = e.label.replace(/^.*:/, '');

    return {
      from: e.source,
      to: e.target,
      label: shortPred,
      color: { color, highlight: color },
      arrows: { to: { enabled: true, scaleFactor: 0.8 } },
      width: isRebuttal ? 2.5 : 1.5,
      font: { color: '#CBD5E1', size: 10, align: 'middle', strokeWidth: 0 }
    };
  });

  const hasAgentNodes = nodes.some(n => n.type === 'talos:AgentNode');
  const agentLegendItem = hasAgentNodes
    ? '<div class="legend-item"><span class="dot" style="background:#A855F7"></span> talos:AgentNode</div>'
    : '';
  // The private-log graph has its own stance vocabulary, so the caller may
  // replace the ontology legend with the colors it actually draws. An empty
  // list hides the legend entirely: the private-log filters above the frame
  // already name every stance, and the overlay would only cover nodes.
  let legendHtml: string;
  if (legend) {
    legendHtml = legend.map(item => {
      const label = item.label.replace(/[&<>"]/g, ch => (
        { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[ch] ?? ch
      ));
      const color = /^#[0-9a-fA-F]{3,8}$/.test(item.color)
        ? item.color
        : '#64748B';
      return `<div class="legend-item"><span class="dot" style="background:${color}"></span> ${label}</div>`;
    }).join('\n    ');
  } else {
    legendHtml = [
      '<div class="legend-item"><span class="dot" style="background:#F59E0B"></span> ibis:Issue</div>',
      '<div class="legend-item"><span class="dot" style="background:#10B981"></span> ibis:Position / AIF</div>',
      '<div class="legend-item"><span class="dot" style="background:#0EA5E9"></span> schema:Person</div>',
      '<div class="legend-item"><span class="dot" style="background:#14B8A6"></span> schema:Organization</div>',
      '<div class="legend-item"><span class="dot" style="background:#8B5CF6"></span> skos:Concept</div>',
      '<div class="legend-item"><span style="color:#EF4444;font-weight:bold;">&#8594;</span> ibis:rebuts</div>',
      '<div class="legend-item"><span style="color:#10B981;font-weight:bold;">&#8594;</span> aif:supports / ibis:endorses</div>',
      agentLegendItem,
    ].filter(Boolean).join('\n    ');
  }
  // The Workflow Studio is a read-only projection of the vault: deleting a
  // node there would only edit the local canvas, and its fullscreen event
  // belongs to Screen 3's layout. Omit both controls in read-only mode.
  const destructiveControls = readOnly
    ? ''
    : '<button class="ctrl-btn btn-delete" onclick="deleteNode()">Delete Node</button>\n    <button class="ctrl-btn btn-fullscreen" id="btn-iframe-fullscreen" onclick="toggleParentFullscreen()" title="Extend RDF Canvas to Fullscreen">Fullscreen</button>';

  const assetBase = `${(import.meta.env.BASE_URL || '/').replace(/\/?$/, '/')}`;
  const visScript = `${assetBase}lib/vis-9.1.2/vis-network.min.js`;
  const visStyle = `${assetBase}lib/vis-9.1.2/vis-network.css`;
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <link rel="stylesheet" href="${visStyle}">
  <script src="${visScript}"></script>
  <style>
    * { box-sizing: border-box; }
    body, html { margin: 0; padding: 0; width: 100%; height: 100%; background: #0B0F19; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; overflow: hidden; }
    #talos-controls {
      position: absolute; top: 12px; left: 12px; z-index: 10;
      display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
      background: rgba(15, 23, 42, 0.9); backdrop-filter: blur(8px);
      padding: 8px 12px; border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 8px;
    }
    #nodeSearch {
      background: #020617; color: #F8FAFC; border: 1px solid #334155;
      padding: 6px 10px; border-radius: 6px; font-size: 12px; width: 180px; outline: none;
    }
    #nodeSearch:focus { border-color: #3B82F6; }
    .ctrl-btn {
      padding: 6px 12px; font-size: 12px; font-weight: 500; border: none; border-radius: 6px;
      cursor: pointer; transition: all 0.15s ease; color: #FFF;
    }
    .btn-search { background: #2563EB; }
    .btn-search:hover { background: #1D4ED8; }
    .btn-reset { background: #475569; }
    .btn-reset:hover { background: #334155; }
    .btn-freeze { background: #D97706; }
    .btn-freeze.active { background: #DC2626; }
    .btn-delete { background: #DC2626; }
    .btn-delete:hover { background: #B91C1C; }
    .btn-fullscreen { background: #4F46E5; }
    .btn-fullscreen:hover { background: #4338CA; }
    #network-viewport { width: 100%; height: 100%; }
    #legend {
      position: absolute; bottom: 12px; left: 12px; z-index: 10;
      background: rgba(15, 23, 42, 0.9); backdrop-filter: blur(8px);
      border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 8px;
      padding: 6px 12px; display: flex; gap: 12px; font-size: 11px; color: #94A3B8; font-family: monospace;
    }
    .legend-item { display: flex; align-items: center; gap: 6px; }
    .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
    /* Suppress default Vis.js hover tooltip box */
    .vis-tooltip, div.vis-tooltip {
      display: none !important;
      opacity: 0 !important;
      visibility: hidden !important;
      pointer-events: none !important;
    }
  </style>
</head>
<body>
  <div id="talos-controls">
    <input type="text" id="nodeSearch" placeholder="Search node (*)..." />
    <button class="ctrl-btn btn-search" onclick="searchNode()">Search</button>
    <button class="ctrl-btn btn-reset" onclick="resetView()">Reset</button>
    <button class="ctrl-btn btn-freeze" id="freezeBtn" onclick="togglePhysics()">Freeze (OFF)</button>
    ${destructiveControls}
  </div>

  ${legendHtml ? `<div id="legend">
    ${legendHtml}
  </div>` : ''}

  <div id="network-viewport"></div>

  <script>
    const nodes = new vis.DataSet(${inlineJson(visNodes)});
    const edges = new vis.DataSet(${inlineJson(visEdges)});
    const container = document.getElementById('network-viewport');

    const data = { nodes: nodes, edges: edges };
    const options = {
      physics: {
        enabled: true,
        solver: 'forceAtlas2Based',
        forceAtlas2Based: {
          gravitationalConstant: -60,
          centralGravity: 0.015,
          springLength: 140,
          springConstant: 0.05,
          damping: 0.88
        },
        stabilization: { iterations: 120 }
      },
      interaction: {
        hover: false,
        navigationButtons: true,
        keyboard: true
      },
      nodes: {
        shadow: { enabled: true, color: 'rgba(0,0,0,0.5)', size: 8 }
      }
    };

    const network = new vis.Network(container, data, options);
    let isPhysicsOn = true;

    // The layout settles after the first paint; without this fit a node that
    // drifts during stabilization can settle outside the visible frame (the
    // private-log graph is short enough for that to happen).
    network.once('stabilizationIterationsDone', function() {
      network.fit({ animation: false });
    });

    function togglePhysics() {
      isPhysicsOn = !isPhysicsOn;
      network.setOptions({ physics: { enabled: isPhysicsOn } });
      const btn = document.getElementById('freezeBtn');
      if (isPhysicsOn) {
        btn.textContent = 'Freeze (OFF)';
        btn.classList.remove('active');
      } else {
        btn.textContent = 'Freeze (ON)';
        btn.classList.add('active');
      }
    }

    function searchNode() {
      const q = document.getElementById('nodeSearch').value.trim();
      if (!q) return;
      const regex = new RegExp(q.replace(/\\*/g, '.*'), 'i');
      const matched = [];
      nodes.forEach(n => {
        if (regex.test(n.label) || regex.test(n.id)) {
          matched.push(n.id);
        }
      });
      if (matched.length > 0) {
        network.selectNodes(matched);
        network.fit({ nodes: matched, animation: true });
      } else {
        alert('No nodes matching "' + q + '" found.');
      }
    }

    function resetView() {
      network.fit({ animation: true });
    }

    function deleteNode() {
      const sel = network.getSelectedNodes();
      if (!sel || sel.length === 0) {
        alert('Select a node on the canvas to delete.');
        return;
      }
      if (confirm('Delete selected node ' + sel[0] + '?')) {
        nodes.remove(sel[0]);
      }
    }

    function toggleParentFullscreen() {
      if (window.parent) {
        window.parent.postMessage({ type: 'TALOS_TOGGLE_FULLSCREEN' }, '*');
      }
    }

    // Node click event triggers Slide-Over HUD in parent container
    network.on('selectNode', function(params) {
      if (params.nodes.length > 0) {
        const item = nodes.get(params.nodes[0]);
        if (item && window.parent) {
          window.parent.postMessage({
            type: '${messageType}',
            node: item.rawNode
          }, '*');
        }
      }
    });

    // Listen for resize triggers from parent container (entering/exiting fullscreen)
    window.addEventListener('message', function(e) {
      if (e.data && (e.data.type === 'TALOS_RESIZE' || e.data.type === 'resize')) {
        if (network) {
          network.redraw();
          setTimeout(function() {
            network.fit({ animation: { duration: 300 } });
          }, 60);
        }
      }
    });

    // A keydown inside the iframe does not reach the parent window. Forward
    // Escape so the parent can leave full screen while the graph has focus.
    window.addEventListener('keydown', function(e) {
      if (e.key === 'Escape' && window.parent) {
        window.parent.postMessage({ type: 'TALOS_ESCAPE' }, '*');
      }
    });

    window.addEventListener('resize', function() {
      if (network) {
        network.redraw();
      }
    });
  </script>
</body>
</html>`;
}
