import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import type { PointerEvent as ReactPointerEvent } from 'react';

import {
  EDGE_COLOR_MAP,
  TYPE_COLOR_MAP,
  abstractLabel,
  type GraphEdgeData,
  type GraphNodeData,
} from '../graph/vis';

/** One node of the hand-rolled force layout. Positions live in a ref so the
 *  simulation can mutate them at 60 fps and a single render counter paints
 *  the result; React state never carries per-frame coordinates. */
interface SimNode {
  id: string;
  node: GraphNodeData;
  x: number;
  y: number;
  vx: number;
  vy: number;
  /** Pinned coordinates while the node is dragged. */
  fx: number | null;
  fy: number | null;
  degree: number;
  radius: number;
}

interface SimLink {
  source: SimNode;
  target: SimNode;
  edge: GraphEdgeData;
}

interface ViewTransform {
  x: number;
  y: number;
  k: number;
}

interface NodeDrag {
  mode: 'node' | 'pan';
  pointerId: number;
  id: string;
  startX: number;
  startY: number;
  originX: number;
  originY: number;
  nodeX: number;
  nodeY: number;
  moved: boolean;
}

export interface ObsidianGraphCanvasProps {
  nodes: GraphNodeData[];
  edges: GraphEdgeData[];
  onSelectNode?: (node: GraphNodeData) => void;
  selectedId?: string | null;
  className?: string;
}

// ── Simulation constants (MindPixel's force layout, hand-rolled) ─────────────
const MIN_ZOOM = 0.15;
const MAX_ZOOM = 4;
const LINK_DISTANCE = 90;
const LINK_STRENGTH = 0.02;
const CHARGE_STRENGTH = -220;
const CHARGE_MAX_DISTANCE = 420;
const CENTER_GRAVITY = 0.008;
const COLLISION_PADDING = 6;
const VELOCITY_DAMPING = 0.82;
// One tick can never throw a node further than this; clustered graphs with a
// strong many-body force are otherwise numerically explosive.
const MAX_SPEED = 24;
const ALPHA_DECAY = 0.985;
const ALPHA_MIN = 0.005;
const ALPHA_RESTART = 0.6;
const FIT_PADDING = 48;
// A two-node graph technically fits at 4x, but that paints 40 px labels.
// MindPixel caps its framing zoom; wheel zoom still spans the full 0.15–4.
const FIT_MAX_ZOOM = 1.6;
const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));

const escapeRegExp = (value: string) =>
  value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

const isBoxNode = (type: GraphNodeData['type']) =>
  type === 'ibis:Issue' || type === 'talos:AgentNode';

export default function ObsidianGraphCanvas({
  nodes,
  edges,
  onSelectNode,
  selectedId = null,
  className = '',
}: ObsidianGraphCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const simRef = useRef<Map<string, SimNode>>(new Map());
  const linksRef = useRef<SimLink[]>([]);
  const alphaRef = useRef(1);
  const rafRef = useRef<number | null>(null);
  const frozenRef = useRef(false);
  const autoFittedRef = useRef(false);
  const dragRef = useRef<NodeDrag | null>(null);
  const [, setFrame] = useState(0);
  const [frozen, setFrozen] = useState(false);
  const [search, setSearch] = useState('');
  const [hover, setHover] = useState<{ id: string; x: number; y: number } | null>(null);
  const [view, setViewState] = useState<ViewTransform>({ x: 0, y: 0, k: 1 });
  const viewRef = useRef(view);

  // Screen-space deltas and the wheel handler need the live transform without
  // re-subscribing; the ref is updated in the same commit as the state.
  const setView = useCallback(
    (updater: ViewTransform | ((previous: ViewTransform) => ViewTransform)) => {
      setViewState(previous => {
        const next = typeof updater === 'function' ? updater(previous) : updater;
        viewRef.current = next;
        return next;
      });
    },
    [],
  );

  const visibleEdges = useMemo(() => {
    const ids = new Set(nodes.map(node => node.id));
    return edges.filter(
      edge => ids.has(edge.source) && ids.has(edge.target));
  }, [nodes, edges]);

  // ── Force loop ────────────────────────────────────────────────────────────
  const simulationStep = useCallback(() => {
    const sims = Array.from(simRef.current.values());
    if (sims.length === 0) return;
    const alpha = alphaRef.current;

    // Many-body repulsion, capped at 420 px so a far-apart pair costs nothing.
    for (let i = 0; i < sims.length; i += 1) {
      const a = sims[i];
      for (let j = i + 1; j < sims.length; j += 1) {
        const b = sims[j];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let squared = dx * dx + dy * dy;
        if (squared > CHARGE_MAX_DISTANCE * CHARGE_MAX_DISTANCE) continue;
        if (squared < 0.0001) {
          // Coincident nodes would divide by zero: separate on a deterministic
          // golden-angle ray so the layout stays reproducible.
          const angle = (i + j) * GOLDEN_ANGLE;
          dx = Math.cos(angle) * 0.5;
          dy = Math.sin(angle) * 0.5;
          squared = dx * dx + dy * dy;
        }
        const distance = Math.sqrt(squared);
        const push = (CHARGE_STRENGTH * alpha) / distance;
        const ux = dx / distance;
        const uy = dy / distance;
        a.vx += ux * push;
        a.vy += uy * push;
        b.vx -= ux * push;
        b.vy -= uy * push;

        const minDistance = a.radius + b.radius + COLLISION_PADDING;
        if (distance < minDistance) {
          const overlap = (minDistance - distance) / 2;
          a.x -= ux * overlap;
          a.y -= uy * overlap;
          b.x += ux * overlap;
          b.y += uy * overlap;
        }
      }
    }

    // Link springs pull towards the ideal distance.
    for (const link of linksRef.current) {
      const dx = link.target.x - link.source.x;
      const dy = link.target.y - link.source.y;
      const distance = Math.max(Math.sqrt(dx * dx + dy * dy), 0.001);
      const force = ((distance - LINK_DISTANCE) / distance)
        * LINK_STRENGTH * alpha;
      link.source.vx += dx * force;
      link.source.vy += dy * force;
      link.target.vx -= dx * force;
      link.target.vy -= dy * force;
    }

    // Gentle gravity towards the origin, then damped integration.
    for (const sim of sims) {
      if (sim.fx !== null && sim.fy !== null) {
        sim.x = sim.fx;
        sim.y = sim.fy;
        sim.vx = 0;
        sim.vy = 0;
        continue;
      }
      sim.vx -= sim.x * CENTER_GRAVITY * alpha;
      sim.vy -= sim.y * CENTER_GRAVITY * alpha;
      sim.vx *= VELOCITY_DAMPING;
      sim.vy *= VELOCITY_DAMPING;
      const speed = Math.hypot(sim.vx, sim.vy);
      if (speed > MAX_SPEED) {
        const scale = MAX_SPEED / speed;
        sim.vx *= scale;
        sim.vy *= scale;
      }
      sim.x += sim.vx;
      sim.y += sim.vy;
    }
  }, []);

  const fitView = useCallback(() => {
    const container = containerRef.current;
    const sims = Array.from(simRef.current.values());
    if (!container || sims.length === 0) return;
    const width = container.clientWidth;
    const height = container.clientHeight;
    if (!width || !height) return;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const sim of sims) {
      minX = Math.min(minX, sim.x - sim.radius);
      minY = Math.min(minY, sim.y - sim.radius);
      maxX = Math.max(maxX, sim.x + sim.radius);
      maxY = Math.max(maxY, sim.y + sim.radius);
    }
    const spanX = Math.max(maxX - minX, 1);
    const spanY = Math.max(maxY - minY, 1);
    const available = {
      width: Math.max(width - FIT_PADDING * 2, 1),
      height: Math.max(height - FIT_PADDING * 2, 1),
    };
    const k = Math.min(
      FIT_MAX_ZOOM,
      Math.max(
        MIN_ZOOM,
        Math.min(available.width / spanX, available.height / spanY),
      ),
    );
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    setView({ k, x: width / 2 - cx * k, y: height / 2 - cy * k });
  }, [setView]);

  const startLoop = useCallback(() => {
    if (rafRef.current !== null || frozenRef.current) return;
    if (alphaRef.current <= ALPHA_MIN) return;
    const tick = () => {
      rafRef.current = null;
      if (frozenRef.current) return;
      simulationStep();
      alphaRef.current *= ALPHA_DECAY;
      setFrame(frame => frame + 1);
      if (alphaRef.current <= ALPHA_MIN) {
        alphaRef.current = 0;
        if (!autoFittedRef.current) {
          autoFittedRef.current = true;
          fitView();
        }
        return;
      }
      rafRef.current = window.requestAnimationFrame(tick);
    };
    rafRef.current = window.requestAnimationFrame(tick);
  }, [fitView, simulationStep]);

  // Rebuild the layout whenever the data changes. A node that survives a
  // refresh keeps its position; a new one enters on the deterministic spiral.
  useEffect(() => {
    const ids = new Set(nodes.map(node => node.id));
    const degree = new Map<string, number>();
    for (const edge of visibleEdges) {
      degree.set(edge.source, (degree.get(edge.source) ?? 0) + 1);
      degree.set(edge.target, (degree.get(edge.target) ?? 0) + 1);
    }
    const previous = simRef.current;
    const next = new Map<string, SimNode>();
    nodes.forEach((node, index) => {
      const radius = Math.min(18, 5 + Math.sqrt(degree.get(node.id) ?? 0));
      const prior = previous.get(node.id);
      if (prior) {
        prior.node = node;
        prior.degree = degree.get(node.id) ?? 0;
        prior.radius = radius;
        next.set(node.id, prior);
        return;
      }
      const angle = index * GOLDEN_ANGLE;
      const orbit = 24 * Math.sqrt(index + 0.5);
      next.set(node.id, {
        id: node.id,
        node,
        x: Math.cos(angle) * orbit,
        y: Math.sin(angle) * orbit,
        vx: 0,
        vy: 0,
        fx: null,
        fy: null,
        degree: degree.get(node.id) ?? 0,
        radius,
      });
    });
    simRef.current = next;
    linksRef.current = visibleEdges.flatMap(edge => {
      const source = next.get(edge.source);
      const target = next.get(edge.target);
      if (!source || !target || !ids.has(edge.source) || !ids.has(edge.target)) {
        return [];
      }
      return [{ source, target, edge }];
    });
    alphaRef.current = 1;
    autoFittedRef.current = false;
    setFrame(frame => frame + 1);
    startLoop();
  }, [nodes, visibleEdges, startLoop]);

  useEffect(() => () => {
    if (rafRef.current !== null) window.cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
  }, []);

  // Container size: the initial measurement centres the viewport, and every
  // later resize re-frames the settled graph (what the old postMessage resize
  // messages did across the iframe boundary).
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    let firstMeasure = true;
    const measure = () => {
      const width = container.clientWidth;
      const height = container.clientHeight;
      if (firstMeasure) {
        firstMeasure = false;
        if (width && height) {
          setView(previous => ({ ...previous, x: width / 2, y: height / 2 }));
        }
      }
      fitView();
    };
    const observer = new ResizeObserver(measure);
    observer.observe(container);
    measure();
    return () => observer.disconnect();
  }, [fitView, setView]);

  // A native, non-passive listener: React's wheel handler is passive in some
  // browsers, which would let the page scroll while the graph zooms.
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const rect = svg.getBoundingClientRect();
      const px = event.clientX - rect.left;
      const py = event.clientY - rect.top;
      const factor = Math.exp(-event.deltaY * 0.0015);
      setView(previous => {
        const k = Math.min(
          MAX_ZOOM, Math.max(MIN_ZOOM, previous.k * factor));
        if (k === previous.k) return previous;
        const ratio = k / previous.k;
        return {
          k,
          x: px - (px - previous.x) * ratio,
          y: py - (py - previous.y) * ratio,
        };
      });
    };
    svg.addEventListener('wheel', onWheel, { passive: false });
    return () => svg.removeEventListener('wheel', onWheel);
  }, [setView]);

  const toggleFreeze = () => {
    const next = !frozenRef.current;
    frozenRef.current = next;
    setFrozen(next);
    if (next) {
      if (rafRef.current !== null) window.cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
      return;
    }
    if (alphaRef.current <= ALPHA_MIN) alphaRef.current = ALPHA_RESTART;
    startLoop();
  };

  // ── Pointer interaction: node drag (pins), background pan, click select ──
  const handlePointerDown = (event: ReactPointerEvent<SVGSVGElement>) => {
    if (event.button !== 0) return;
    const target = event.target as Element | null;
    const group = target?.closest?.('[data-node-id]') ?? null;
    const svg = svgRef.current;
    event.preventDefault();
    try {
      svg?.setPointerCapture(event.pointerId);
    } catch {
      // Pointer capture is an optimisation; the handlers below still work.
    }
    if (group) {
      const id = group.getAttribute('data-node-id') ?? '';
      const sim = simRef.current.get(id);
      if (!sim) return;
      dragRef.current = {
        mode: 'node',
        pointerId: event.pointerId,
        id,
        startX: event.clientX,
        startY: event.clientY,
        originX: 0,
        originY: 0,
        nodeX: sim.x,
        nodeY: sim.y,
        moved: false,
      };
      sim.fx = sim.x;
      sim.fy = sim.y;
      setHover(null);
      // Pinning alone moves nothing: a plain click must not disturb the
      // layout. Moving the pointer is what reheats the simulation.
      return;
    }
    dragRef.current = {
      mode: 'pan',
      pointerId: event.pointerId,
      id: '',
      startX: event.clientX,
      startY: event.clientY,
      originX: viewRef.current.x,
      originY: viewRef.current.y,
      nodeX: 0,
      nodeY: 0,
      moved: false,
    };
  };

  const handlePointerMove = (event: ReactPointerEvent<SVGSVGElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    const dx = event.clientX - drag.startX;
    const dy = event.clientY - drag.startY;
    if (Math.abs(dx) > 2 || Math.abs(dy) > 2) drag.moved = true;
    if (drag.mode === 'node') {
      const sim = simRef.current.get(drag.id);
      if (!sim) return;
      const k = viewRef.current.k;
      sim.x = drag.nodeX + dx / k;
      sim.y = drag.nodeY + dy / k;
      sim.fx = sim.x;
      sim.fy = sim.y;
      setFrame(frame => frame + 1);
      // The first real movement wakes a settled layout so the freed nodes
      // relax around the drop; a click that never moves never gets here.
      if (drag.moved && alphaRef.current <= ALPHA_MIN) {
        alphaRef.current = ALPHA_RESTART;
        startLoop();
      }
      return;
    }
    setView(previous => ({
      ...previous,
      x: drag.originX + dx,
      y: drag.originY + dy,
    }));
  };

  const finishDrag = (event: ReactPointerEvent<SVGSVGElement>, select: boolean) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    dragRef.current = null;
    try {
      svgRef.current?.releasePointerCapture(event.pointerId);
    } catch {
      // The pointer may already be gone; nothing to release.
    }
    if (drag.mode !== 'node') return;
    const sim = simRef.current.get(drag.id);
    if (!sim) return;
    sim.fx = null;
    sim.fy = null;
    if (!drag.moved) {
      if (select) onSelectNode?.(sim.node);
      return;
    }
    if (alphaRef.current <= ALPHA_MIN) alphaRef.current = ALPHA_RESTART;
    startLoop();
  };

  const hoverPosition = (event: ReactPointerEvent<SVGGElement>) => {
    const rect = containerRef.current?.getBoundingClientRect();
    return {
      x: event.clientX - (rect?.left ?? 0) + 14,
      y: event.clientY - (rect?.top ?? 0) - 10,
    };
  };

  // ── Render-time projections ──────────────────────────────────────────────
  const simNodes = Array.from(simRef.current.values());
  const matcher = useMemo(() => {
    const query = search.trim();
    if (!query) return null;
    const pattern = query.split('*').map(escapeRegExp).join('.*');
    const regex = new RegExp(pattern, 'i');
    return (node: GraphNodeData) =>
      regex.test(node.label || '') || regex.test(node.id);
  }, [search]);

  const nodeTypes = useMemo(
    () => Array.from(new Set(nodes.map(node => node.type))),
    [nodes],
  );
  const edgeTypes = useMemo(
    () => Array.from(new Set(visibleEdges.map(edge => edge.type))),
    [visibleEdges],
  );
  const hovered = hover ? simRef.current.get(hover.id) : null;

  return (
    <div
      ref={containerRef}
      className={`relative h-full w-full min-h-0 overflow-hidden bg-slate-950 ${className}`}
    >
      <div className="absolute left-2 top-2 z-20 flex flex-wrap items-center gap-1.5">
        <input
          id="obsidian-graph-search"
          type="text"
          value={search}
          onChange={event => setSearch(event.target.value)}
          placeholder="Search node (*)..."
          aria-label="Search graph nodes"
          className="w-40 rounded-md border border-slate-700 bg-slate-950/90 px-2 py-1 text-[11px] text-slate-100 outline-none placeholder:text-slate-500 focus:border-sky-500"
        />
        <button
          id="obsidian-graph-freeze"
          type="button"
          aria-pressed={frozen}
          onClick={toggleFreeze}
          title={frozen
            ? 'Resume the force simulation'
            : 'Freeze the force simulation'}
          className={`rounded-md border px-2 py-1 text-[11px] font-medium transition-colors ${
            frozen
              ? 'border-amber-500/60 bg-amber-500/20 text-amber-200 hover:bg-amber-500/30'
              : 'border-slate-700 bg-slate-800/80 text-slate-300 hover:bg-slate-700'
          }`}
        >
          {frozen ? 'Resume' : 'Freeze'}
        </button>
        <button
          id="obsidian-graph-fit"
          type="button"
          onClick={fitView}
          title="Fit every node into the viewport"
          className="rounded-md border border-slate-700 bg-slate-800/80 px-2 py-1 text-[11px] font-medium text-slate-300 transition-colors hover:bg-slate-700"
        >
          Fit
        </button>
      </div>

      <div className="absolute right-2 top-2 z-20 rounded-md border border-slate-800 bg-slate-950/85 px-2 py-1 font-mono text-[10px] text-slate-400">
        {nodes.length} nodes · {visibleEdges.length} edges
      </div>

      <svg
        id="talos-obsidian-graph"
        ref={svgRef}
        data-zoom={view.k.toFixed(3)}
        role="img"
        aria-label="Obsidian-style native force graph"
        className="block h-full w-full touch-none select-none"
        style={{ cursor: dragRef.current ? 'grabbing' : 'grab' }}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={event => finishDrag(event, true)}
        onPointerCancel={event => finishDrag(event, false)}
        onPointerLeave={() => setHover(null)}
      >
        <rect x={0} y={0} width="100%" height="100%" fill="transparent" />
        <g transform={`translate(${view.x} ${view.y}) scale(${view.k})`}>
          <g aria-hidden="true">
            {linksRef.current.map(link => (
              <line
                key={`${link.edge.source}->${link.edge.target}:${link.edge.type}`}
                data-edge-type={link.edge.type}
                x1={link.source.x}
                y1={link.source.y}
                x2={link.target.x}
                y2={link.target.y}
                stroke={EDGE_COLOR_MAP[link.edge.type] || '#64748B'}
                strokeWidth={1.2}
                strokeOpacity={0.55}
              />
            ))}
          </g>
          <g>
            {simNodes.map(sim => {
              const node = sim.node;
              const color = TYPE_COLOR_MAP[node.type] || '#0EA5E9';
              const dimmed = matcher ? !matcher(node) : false;
              const selected = selectedId === node.id;
              const stroke = selected ? '#F8FAFC' : '#0F172A';
              const strokeWidth = selected ? 2.5 : 1.5;
              const box = isBoxNode(node.type);
              return (
                <g
                  key={node.id}
                  data-node-id={node.id}
                  data-node-type={node.type}
                  data-label={node.label}
                  data-pos={`${sim.x.toFixed(2)},${sim.y.toFixed(2)}`}
                  data-dimmed={dimmed ? 'true' : 'false'}
                  transform={`translate(${sim.x} ${sim.y})`}
                  style={{
                    opacity: dimmed ? 0.15 : 1,
                    cursor: 'pointer',
                    transition: 'opacity 120ms ease',
                  }}
                  onPointerEnter={event => setHover({
                    id: node.id,
                    ...hoverPosition(event),
                  })}
                  onPointerMove={event => setHover({
                    id: node.id,
                    ...hoverPosition(event),
                  })}
                  onPointerLeave={() => setHover(previous => (
                    previous?.id === node.id ? null : previous
                  ))}
                >
                  {box ? (
                    <rect
                      x={-sim.radius * 1.3}
                      y={-sim.radius * 0.7}
                      width={sim.radius * 2.6}
                      height={sim.radius * 1.4}
                      rx={4}
                      fill={color}
                      stroke={stroke}
                      strokeWidth={strokeWidth}
                    />
                  ) : (
                    <circle
                      r={sim.radius}
                      fill={color}
                      stroke={stroke}
                      strokeWidth={strokeWidth}
                    />
                  )}
                  <text
                    y={sim.radius + (box ? 4 : 12)}
                    textAnchor="middle"
                    fill="#CBD5E1"
                    fontSize={10}
                    fontFamily="Inter, sans-serif"
                    style={{ pointerEvents: 'none' }}
                  >
                    {abstractLabel(node.label)}
                  </text>
                </g>
              );
            })}
          </g>
        </g>
      </svg>

      <div
        className="obsidian-graph-tooltip pointer-events-none absolute z-30 rounded-md border border-slate-700 bg-slate-900/95 px-2.5 py-1.5 shadow-xl"
        style={{
          left: hover?.x ?? 0,
          top: hover?.y ?? 0,
          opacity: hovered ? 1 : 0,
          transition: 'opacity 120ms ease',
        }}
      >
        <div className="text-[11px] font-semibold text-slate-100">
          {hovered ? abstractLabel(hovered.node.label) : ''}
        </div>
        <div className="font-mono text-[10px] text-slate-400">
          {hovered
            ? `${hovered.node.type} · ${hovered.degree} link${hovered.degree === 1 ? '' : 's'}`
            : ''}
        </div>
      </div>

      <div className="obsidian-graph-legend absolute bottom-2 left-2 z-20 flex max-w-[calc(100%-1rem)] flex-wrap gap-x-3 gap-y-1 rounded-md border border-slate-800 bg-slate-950/85 px-2 py-1.5 text-[10px] text-slate-400">
        {nodeTypes.map(type => (
          <span key={type} className="flex items-center gap-1">
            <span
              className="inline-block h-2 w-2 rounded-full"
              style={{ backgroundColor: TYPE_COLOR_MAP[type] || '#0EA5E9' }}
            />
            {type}
          </span>
        ))}
        {edgeTypes.map(type => (
          <span key={`edge:${type}`} className="flex items-center gap-1">
            <span
              className="font-bold"
              style={{ color: EDGE_COLOR_MAP[type] || '#64748B' }}
            >
              →
            </span>
            {type}
          </span>
        ))}
      </div>
    </div>
  );
}
