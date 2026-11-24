import { useEffect, useMemo, useRef, useState } from 'react';
import type {
  CSSProperties,
  MouseEvent as ReactMouseEvent,
  PointerEvent as ReactPointerEvent,
  ReactNode,
} from 'react';
import {
  AlertCircle,
  FileText,
  Layers,
  Link2,
  MessageSquare,
} from 'lucide-react';

import type {
  ObsidianCanvasEdge,
  ObsidianCanvasNode,
  ObsidianCanvasResponse,
  ObsidianCanvasSide,
} from '../api';
import { domSafe } from './domSafe';

/** Authored canvas coordinates, not screen pixels. Keeping the override in
 *  the .canvas's own space means a resize re-fits the layout without undoing
 *  the drag. */
export interface CanvasNodePosition {
  x: number;
  y: number;
  /** Authored canvas width/height overrides, in .canvas coordinates. */
  width?: number;
  height?: number;
}

export interface CanvasSpatialViewProps {
  canvas: ObsidianCanvasResponse;
  /** Session-only position and size overrides; the .canvas file is never
   *  written. Reset restores the authored layout. */
  positions?: Record<string, CanvasNodePosition>;
  /** Agent ids whose chat cells are open; those cards carry a badge. */
  openChatIds?: string[];
  /** Agent ids whose inline chat cell is expanded on the canvas. */
  expandedChatIds?: string[];
  /** Render the body of an expanded cell; this view owns its chrome. */
  renderChatCell?: (node: ObsidianCanvasNode) => ReactNode;
  /** Close one expanded cell. */
  onCloseChat?: (node: ObsidianCanvasNode) => void;
  /** Commit moved cards' coordinates and resized cards' dimensions. */
  onMoveNodes?: (moves: Record<string, CanvasNodePosition>) => void;
  /** A connection was dragged from an agent card side to another agent. */
  onCreateEdge?: (edge: ObsidianCanvasEdge) => void;
  /** Remove a connection from this session's schema. */
  onDeleteEdge?: (edge: ObsidianCanvasEdge) => void;
  /** Open, focus or close this agent's conversation cell. */
  onInterrogate: (node: ObsidianCanvasNode) => void;
  /** A plain click on an agent card opens that persona's integrated
   *  workspace. Shift/ctrl clicks stay additive selection only, and a drag
   *  never opens anything. */
  onOpenAgent?: (node: ObsidianCanvasNode) => void;
  /** Arm drag-select: dragging empty space draws a marquee. Clicking a card
   *  always selects it; shift/ctrl adds or removes one card. */
  selectionMode?: boolean;
  /** Controlled selection. The parent owns it so the inspector and the
   *  toolbar's count stay in sync with the rings on the canvas. */
  selectedIds?: string[];
  onSelectionChange?: (ids: string[]) => void;
  /** The card the inspector should describe (last clicked or first marquee
   *  hit). ``null`` when the selection is empty. */
  onFocusNode?: (node: ObsidianCanvasNode | null) => void;
}

interface Rect {
  left: number;
  top: number;
  width: number;
  height: number;
}

interface EdgeGeometry {
  key: string;
  edge: ObsidianCanvasEdge;
  path: string;
  label?: string;
  labelX: number;
  labelY: number;
}

const VIEW_PADDING = 56;
const MIN_SCALE = 0.28;
const DRAG_THRESHOLD = 4;
const ZOOM_MIN = 0.5;
const ZOOM_MAX = 3;
const ZOOM_STEP = 0.25;
/** A card may shrink to fit its header, but never to nothing. */
const MIN_NODE_WIDTH = 140;
const MIN_NODE_HEIGHT = 80;
const EMPTY_POSITIONS: Record<string, CanvasNodePosition> = {};
const EMPTY_EDGES: ObsidianCanvasEdge[] = [];

/** The four connection anchors, at the midpoint of each card side. */
const CONNECT_SIDES: ObsidianCanvasSide[] = ['top', 'right', 'bottom', 'left'];
const CONNECT_ANCHOR_CLASS: Record<ObsidianCanvasSide, string> = {
  top: 'left-1/2 top-0.5 -translate-x-1/2',
  right: 'right-0.5 top-1/2 -translate-y-1/2',
  bottom: 'left-1/2 bottom-0.5 -translate-x-1/2',
  left: 'left-0.5 top-1/2 -translate-y-1/2',
};
const EMPTY_IDS: string[] = [];

function clampZoom(value: number): number {
  return Math.max(ZOOM_MIN, Math.min(ZOOM_MAX,
    Math.round(value * 100) / 100));
}

interface PanSession {
  pointerId: number;
  startClientX: number;
  startClientY: number;
  scrollLeft: number;
  scrollTop: number;
  moved: boolean;
}

interface DragSession {
  pointerId: number;
  startClientX: number;
  startClientY: number;
  scale: number;
  moved: boolean;
  origins: Map<string, CanvasNodePosition>;
  /** Most negative offset allowed before a card would leave the content. */
  minDx: number;
  minDy: number;
}

interface ConnectionDraft {
  pointerId: number;
  fromNode: string;
  fromSide: ObsidianCanvasSide;
  startX: number;
  startY: number;
  x: number;
  y: number;
}

interface ResizeSession {
  pointerId: number;
  nodeId: string;
  startClientX: number;
  startClientY: number;
  scale: number;
  x: number;
  y: number;
  width: number;
  height: number;
  moved: boolean;
}

interface MarqueeRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

interface MarqueeSession {
  pointerId: number;
  /** Pointer origin in content coordinates, not client coordinates. */
  startX: number;
  startY: number;
  currentX: number;
  currentY: number;
  additive: boolean;
  moved: boolean;
  /** Card under the initial press, so a click still selects without a drag. */
  downNodeId: string | null;
}

function agentIdOf(node: ObsidianCanvasNode): string {
  return node.agent_id || node.id;
}

function isHttpUrl(value: string | undefined): value is string {
  return !!value && /^https?:\/\//i.test(value);
}

function nodeRects(
  nodes: ObsidianCanvasNode[],
  width: number,
  height: number,
  positions: Record<string, CanvasNodePosition> = {},
  zoom = 1
): { rects: Map<string, Rect>; contentWidth: number; contentHeight: number; scale: number } {
  if (nodes.length === 0) {
    return {
      rects: new Map(),
      contentWidth: width,
      contentHeight: height,
      scale: 1,
    };
  }

  const minX = Math.min(...nodes.map(node => node.x));
  const minY = Math.min(...nodes.map(node => node.y));
  const maxX = Math.max(...nodes.map(node => node.x + node.width));
  const maxY = Math.max(...nodes.map(node => node.y + node.height));
  const bboxWidth = Math.max(1, maxX - minX);
  const bboxHeight = Math.max(1, maxY - minY);

  const availableWidth = Math.max(120, width - VIEW_PADDING * 2);
  const availableHeight = Math.max(120, height - VIEW_PADDING * 2);
  // Fit the authored layout once. Re-fitting after every drag would move all
  // cards under the cursor; scrollable content grows instead.
  const fitScale = Math.max(
    MIN_SCALE,
    Math.min(1, availableWidth / bboxWidth, availableHeight / bboxHeight)
  );
  // Zoom multiplies the fit, so 100% always means "the authored layout fits".
  const scale = fitScale * zoom;

  // Keep a centred layout when the canvas is smaller than the viewport, and
  // let the outer container scroll when the minimum readable scale overflows.
  const contentWidth = Math.max(bboxWidth * scale + VIEW_PADDING * 2, width);
  const contentHeight = Math.max(bboxHeight * scale + VIEW_PADDING * 2, height);
  const offsetX = (contentWidth - bboxWidth * scale) / 2 - minX * scale;
  const offsetY = (contentHeight - bboxHeight * scale) / 2 - minY * scale;

  const rects = new Map<string, Rect>();
  let grownWidth = contentWidth;
  let grownHeight = contentHeight;
  for (const node of nodes) {
    const position = positions[node.id];
    const x = position?.x ?? node.x;
    const y = position?.y ?? node.y;
    const width = position?.width ?? node.width;
    const height = position?.height ?? node.height;
    const rect = {
      left: offsetX + x * scale,
      top: offsetY + y * scale,
      width: width * scale,
      height: height * scale,
    };
    rects.set(node.id, rect);
    grownWidth = Math.max(grownWidth, rect.left + rect.width + VIEW_PADDING);
    grownHeight = Math.max(grownHeight, rect.top + rect.height + VIEW_PADDING);
  }

  return {
    rects,
    contentWidth: grownWidth,
    contentHeight: grownHeight,
    scale,
  };
}

function sidePoint(rect: Rect, side: ObsidianCanvasSide): { x: number; y: number } {
  switch (side) {
    case 'top':
      return { x: rect.left + rect.width / 2, y: rect.top };
    case 'bottom':
      return { x: rect.left + rect.width / 2, y: rect.top + rect.height };
    case 'left':
      return { x: rect.left, y: rect.top + rect.height / 2 };
    default:
      return { x: rect.left + rect.width, y: rect.top + rect.height / 2 };
  }
}

/** A dashed preview from the chosen side midpoint to the pointer. */
function connectionPreviewPath(draft: ConnectionDraft): string {
  const handle = Math.max(36, Math.min(150,
    Math.hypot(draft.x - draft.startX, draft.y - draft.startY) * 0.38));
  let c1x = draft.startX;
  let c1y = draft.startY;
  let c2x = draft.x;
  let c2y = draft.y;
  switch (draft.fromSide) {
    case 'left':
      c1x -= handle;
      c2x += handle;
      break;
    case 'right':
      c1x += handle;
      c2x -= handle;
      break;
    case 'top':
      c1y -= handle;
      c2y += handle;
      break;
    default:
      c1y += handle;
      c2y -= handle;
      break;
  }
  return `M ${draft.startX} ${draft.startY} C ${c1x} ${c1y}, `
    + `${c2x} ${c2y}, ${draft.x} ${draft.y}`;
}

function sideOffset(
  point: { x: number; y: number },
  side: ObsidianCanvasSide,
  distance: number
): { x: number; y: number } {
  switch (side) {
    case 'top':
      return { x: point.x, y: point.y - distance };
    case 'bottom':
      return { x: point.x, y: point.y + distance };
    case 'left':
      return { x: point.x - distance, y: point.y };
    default:
      return { x: point.x + distance, y: point.y };
  }
}

function opposite(side: ObsidianCanvasSide): ObsidianCanvasSide {
  switch (side) {
    case 'top':
      return 'bottom';
    case 'bottom':
      return 'top';
    case 'left':
      return 'right';
    default:
      return 'left';
  }
}

function centerInside(rect: Rect, container: Rect): boolean {
  const centerX = rect.left + rect.width / 2;
  const centerY = rect.top + rect.height / 2;
  return centerX >= container.left
    && centerX <= container.left + container.width
    && centerY >= container.top
    && centerY <= container.top + container.height;
}

function rectsIntersect(a: Rect, b: Rect): boolean {
  return a.left < b.left + b.width
    && a.left + a.width > b.left
    && a.top < b.top + b.height
    && a.top + a.height > b.top;
}

function nearestSides(from: Rect, to: Rect): [ObsidianCanvasSide, ObsidianCanvasSide] {
  const dx = (to.left + to.width / 2) - (from.left + from.width / 2);
  const dy = (to.top + to.height / 2) - (from.top + from.height / 2);
  if (Math.abs(dx) >= Math.abs(dy)) {
    return dx >= 0 ? ['right', 'left'] : ['left', 'right'];
  }
  return dy >= 0 ? ['bottom', 'top'] : ['top', 'bottom'];
}

function buildEdgeGeometry(
  edges: ObsidianCanvasEdge[],
  rects: Map<string, Rect>
): EdgeGeometry[] {
  const paths: EdgeGeometry[] = [];
  edges.forEach((edge, index) => {
    const from = rects.get(edge.fromNode);
    const to = rects.get(edge.toNode);
    if (!from || !to) return;

    const [defaultFrom, defaultTo] = nearestSides(from, to);
    const fromSide = edge.fromSide || defaultFrom;
    const toSide = edge.toSide || defaultTo;
    const start = sidePoint(from, fromSide);
    const end = sidePoint(to, toSide);
    const distance = Math.max(
      36,
      Math.min(150, Math.hypot(end.x - start.x, end.y - start.y) * 0.38)
    );
    const controlA = sideOffset(start, fromSide, distance);
    const controlB = sideOffset(end, toSide, distance);
    const path = [
      `M ${start.x.toFixed(2)} ${start.y.toFixed(2)}`,
      `C ${controlA.x.toFixed(2)} ${controlA.y.toFixed(2)},`,
      `${controlB.x.toFixed(2)} ${controlB.y.toFixed(2)},`,
      `${end.x.toFixed(2)} ${end.y.toFixed(2)}`,
    ].join(' ');

    paths.push({
      key: edge.id || `${edge.fromNode}-${edge.toNode}-${index}`,
      edge,
      path,
      label: edge.label,
      labelX: (start.x + end.x) / 2,
      // A small lift keeps a label off the curve's arrowhead at short edges.
      labelY: (start.y + end.y) / 2 - 6,
    });
  });
  return paths;
}

function nodeStyle(rect: Rect, zIndex: number): CSSProperties {
  return {
    left: rect.left,
    top: rect.top,
    width: rect.width,
    height: rect.height,
    zIndex,
  };
}

function ResizeHandle({
  onPointerDown,
  onPointerMove,
  onPointerUp,
  onPointerCancel,
}: {
  onPointerDown: (event: ReactPointerEvent<HTMLElement>) => void;
  onPointerMove: (event: ReactPointerEvent<HTMLElement>) => void;
  onPointerUp: (event: ReactPointerEvent<HTMLElement>) => void;
  onPointerCancel: (event: ReactPointerEvent<HTMLElement>) => void;
}) {
  return (
    <span
      data-resize-handle="true"
      title="Drag to resize (Shift keeps the aspect ratio)"
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerCancel}
      onClick={event => event.stopPropagation()}
      className="absolute bottom-0.5 right-0.5 z-20 h-3.5 w-3.5 cursor-nwse-resize rounded-[3px] border border-fuchsia-300/80 bg-fuchsia-500/40 opacity-40 shadow-sm transition-opacity hover:opacity-100"
    />
  );
}

function NodeCard({
  node,
  rect,
  selected,
  selectionMode,
  chatOpen,
  expanded,
  interrogateId,
  dragging,
  resizing,
  resizable,
  connectable,
  connectionTarget,
  onSelect,
  onInterrogate,
  onPointerDown,
  onPointerMove,
  onPointerUp,
  onPointerCancel,
  onResizeStart,
  onResizeMove,
  onResizeUp,
  onResizeCancel,
  onConnectStart,
  onConnectMove,
  onConnectUp,
  onConnectCancel,
}: {
  node: ObsidianCanvasNode;
  rect: Rect;
  selected: boolean;
  selectionMode: boolean;
  chatOpen: boolean;
  expanded: boolean;
  /** Unique per card: a second card for one persona must not reuse the id. */
  interrogateId: string;
  dragging: boolean;
  resizing: boolean;
  resizable: boolean;
  connectable: boolean;
  connectionTarget: boolean;
  onSelect: (event: ReactMouseEvent<HTMLElement>) => void;
  onInterrogate: () => void;
  onPointerDown: (event: ReactPointerEvent<HTMLElement>) => void;
  onPointerMove: (event: ReactPointerEvent<HTMLElement>) => void;
  onPointerUp: (event: ReactPointerEvent<HTMLElement>) => void;
  onPointerCancel: (event: ReactPointerEvent<HTMLElement>) => void;
  onResizeStart: (event: ReactPointerEvent<HTMLElement>) => void;
  onResizeMove: (event: ReactPointerEvent<HTMLElement>) => void;
  onResizeUp: (event: ReactPointerEvent<HTMLElement>) => void;
  onResizeCancel: (event: ReactPointerEvent<HTMLElement>) => void;
  onConnectStart: (
    event: ReactPointerEvent<HTMLElement>,
    side: ObsidianCanvasSide,
  ) => void;
  onConnectMove: (event: ReactPointerEvent<HTMLElement>) => void;
  onConnectUp: (event: ReactPointerEvent<HTMLElement>) => void;
  onConnectCancel: (event: ReactPointerEvent<HTMLElement>) => void;
}) {
  if (node.type === 'group') {
    return (
      <div
        id={`spatial-node-${domSafe(node.id)}`}
        data-node-id={node.id}
        data-node-type="group"
        data-spatial-draggable="true"
        style={nodeStyle(rect, resizing ? 6 : dragging ? 5 : 0)}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerCancel}
        className={`absolute touch-none select-none overflow-hidden rounded-2xl border border-dashed bg-fuchsia-500/[0.035] ${
          selectionMode ? 'cursor-crosshair' : 'cursor-grab active:cursor-grabbing'
        } ${
          resizing
            ? 'border-fuchsia-400/80 ring-2 ring-fuchsia-400/40'
            : dragging
              ? 'border-fuchsia-400/70 ring-2 ring-fuchsia-500/25'
              : 'border-fuchsia-500/25'
        }`}
      >
        <span className="absolute left-3 top-2 right-3 truncate text-[10px] font-semibold uppercase tracking-wider text-fuchsia-300/80">
          {node.label}
        </span>
        {resizable && (
          <ResizeHandle
            onPointerDown={onResizeStart}
            onPointerMove={onResizeMove}
            onPointerUp={onResizeUp}
            onPointerCancel={onResizeCancel}
          />
        )}
      </div>
    );
  }

  const tight = rect.height < 132;
  const compact = rect.height < 178;
  const agentId = agentIdOf(node);
  const snippet = String(node.systemPrompt || node.text || '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 220);

  const shellClass = node.is_agent
    ? selected || chatOpen
      ? 'border-fuchsia-400/80 bg-slate-900/95 shadow-lg shadow-fuchsia-950/30 ring-2 ring-fuchsia-500/40'
      : 'border-fuchsia-500/35 bg-slate-900/95 shadow-lg shadow-slate-950/40 hover:border-fuchsia-400/70'
    : selected
      ? 'border-fuchsia-400/80 bg-slate-900/95 shadow-lg shadow-fuchsia-950/30 ring-2 ring-fuchsia-500/40'
      : node.missing
        ? 'border-amber-500/40 bg-amber-950/20'
        : 'border-slate-700/80 bg-slate-900/95 hover:border-slate-600';

  return (
    <article
      id={`spatial-node-${domSafe(node.id)}`}
      data-node-id={node.id}
      data-node-type={node.type}
      data-agent-id={node.is_agent ? agentId : undefined}
      data-spatial-agent={node.is_agent ? 'true' : undefined}
      data-spatial-draggable="true"
      data-spatial-selected={selected ? 'true' : undefined}
      aria-selected={selected}
      style={nodeStyle(rect, resizing ? 6 : dragging ? 5 : 3)}
      onClick={onSelect}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerCancel}
      className={`group absolute touch-none select-none overflow-hidden rounded-xl border p-2.5 text-slate-200 transition-colors ${
        selectionMode && !selected
          ? 'cursor-crosshair'
          : resizing
            ? 'cursor-nwse-resize'
            : dragging
              ? 'cursor-grabbing'
              : 'cursor-grab'
      } ${resizing ? 'ring-2 ring-fuchsia-400/50' : ''} ${
        connectionTarget ? 'outline outline-2 outline-emerald-400/80' : ''
      } ${shellClass}`}
    >
      <div className="flex h-full min-h-0 flex-col">
        <div className="flex min-w-0 items-start gap-1.5">
          <span
            className={`mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-md border ${
              node.is_agent
                ? 'border-fuchsia-500/30 bg-fuchsia-500/10 text-fuchsia-300'
                : 'border-slate-700 bg-slate-950 text-slate-400'
            }`}
          >
            {node.type === 'file' ? (
              <FileText className="h-3 w-3" />
            ) : node.type === 'link' ? (
              <Link2 className="h-3 w-3" />
            ) : (
              <FileText className="h-3 w-3" />
            )}
          </span>
          <div className="min-w-0 flex-1">
            <div
              title={node.label}
              className="truncate text-[11px] font-semibold leading-tight text-white"
            >
              {node.label || node.id}
            </div>
            <code className="block truncate text-[9px] font-mono leading-tight text-slate-500">
              {node.is_agent ? agentId : node.note_path || node.file || node.type}
            </code>
          </div>
          {chatOpen && (
            <span className="shrink-0 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 text-[8px] font-mono uppercase tracking-wide text-emerald-300">
              open
            </span>
          )}
        </div>

        {!tight && node.is_agent && (
          <div className="mt-1.5 flex flex-wrap gap-1">
            <span className="max-w-full truncate rounded-full border border-sky-500/25 bg-sky-500/10 px-1.5 py-0.5 text-[8px] font-mono text-sky-300">
              {node.model || 'default'}
            </span>
            <span className="max-w-full truncate rounded-full border border-fuchsia-500/25 bg-fuchsia-500/10 px-1.5 py-0.5 text-[8px] font-mono text-fuchsia-300">
              {node.pipeline || 'default'}
            </span>
          </div>
        )}

        {(!compact || node.type === 'text') && (
          <p className={`mt-1.5 line-clamp-3 text-[10px] leading-snug text-slate-400 ${
            node.type === 'text' ? 'whitespace-pre-wrap' : ''
          }`}>
            {node.type === 'text'
              ? (String(node.text || '').trim() || 'Empty text card.')
              : snippet || (node.is_agent
                ? 'This note has no prompt body yet.'
                : 'No preview available.')}
          </p>
        )}

        {node.missing && (
          <div className="mt-1.5 flex items-center gap-1 text-[9px] text-amber-300">
            <AlertCircle className="h-3 w-3 shrink-0" />
            <span className="truncate">Missing note or asset</span>
          </div>
        )}

        {node.type === 'link' && isHttpUrl(node.url) && (
          <a
            href={node.url}
            target="_blank"
            rel="noreferrer"
            className="mt-1.5 block truncate text-[9px] text-sky-300 underline decoration-sky-500/40"
            onClick={event => event.stopPropagation()}
          >
            {node.url}
          </a>
        )}

        {node.is_agent && (
          <div className="mt-auto pt-1.5">
            <button
              type="button"
              id={interrogateId}
              aria-pressed={expanded}
              data-inline-chat-state={expanded ? 'open' : 'closed'}
              onClick={event => {
                event.stopPropagation();
                onInterrogate();
              }}
              disabled={!String(node.systemPrompt || '').trim()}
              title={
                String(node.systemPrompt || '').trim()
                  ? (expanded
                    ? `Minimize ${node.label}'s chat`
                    : `Interrogate ${node.label}`)
                  : 'Add a prompt body to this note before chatting.'
              }
              className={`flex w-full items-center justify-center gap-1 rounded-md px-1.5 py-1 text-[9px] font-semibold text-white transition-colors disabled:cursor-not-allowed disabled:bg-slate-800 disabled:text-slate-500 ${
                expanded
                  ? 'bg-slate-700 hover:bg-slate-600'
                  : 'bg-fuchsia-600 hover:bg-fuchsia-500'
              }`}
            >
              <MessageSquare className="h-2.5 w-2.5" />
              <span>{expanded ? 'Minimize' : 'Interrogate'}</span>
            </button>
          </div>
        )}
      </div>
      {connectable && CONNECT_SIDES.map(side => (
        <span
          key={side}
          data-connect-anchor={side}
          title={`Draw a connection from the ${side} side`}
          onPointerDown={event => onConnectStart(event, side)}
          onPointerMove={onConnectMove}
          onPointerUp={onConnectUp}
          onPointerCancel={onConnectCancel}
          onClick={event => event.stopPropagation()}
          className={`absolute z-20 h-2.5 w-2.5 cursor-crosshair rounded-full border border-fuchsia-300/90 bg-slate-950 shadow-sm transition-opacity hover:bg-fuchsia-500 ${
            selected
              ? 'pointer-events-auto opacity-100'
              : 'pointer-events-none opacity-0 group-hover:pointer-events-auto group-hover:opacity-100'
          } ${CONNECT_ANCHOR_CLASS[side]}`}
        />
      ))}
      {resizable && (
        <ResizeHandle
          onPointerDown={onResizeStart}
          onPointerMove={onResizeMove}
          onPointerUp={onResizeUp}
          onPointerCancel={onResizeCancel}
        />
      )}
    </article>
  );
}

export default function CanvasSpatialView({
  canvas,
  positions = EMPTY_POSITIONS,
  openChatIds = [],
  expandedChatIds = EMPTY_IDS,
  renderChatCell,
  onCloseChat,
  onMoveNodes,
  onCreateEdge,
  onDeleteEdge,
  onInterrogate,
  onOpenAgent,
  selectionMode = false,
  selectedIds = EMPTY_IDS,
  onSelectionChange,
  onFocusNode,
}: CanvasSpatialViewProps) {
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const contentRef = useRef<HTMLDivElement | null>(null);
  const [viewport, setViewport] = useState({ width: 0, height: 0 });
  const [zoom, setZoom] = useState(1);
  const [marquee, setMarquee] = useState<MarqueeRect | null>(null);
  const marqueeRef = useRef<MarqueeSession | null>(null);
  const panRef = useRef<PanSession | null>(null);
  const marqueeHandledClickRef = useRef(false);
  const dragRef = useRef<DragSession | null>(null);
  const resizeRef = useRef<ResizeSession | null>(null);
  const connectionRef = useRef<ConnectionDraft | null>(null);
  const suppressClickRef = useRef(false);
  const [draggingIds, setDraggingIds] = useState<string[]>([]);
  const [resizingId, setResizingId] = useState<string | null>(null);
  const [connectionDraft, setConnectionDraft] =
    useState<ConnectionDraft | null>(null);
  const [connectTargetId, setConnectTargetId] =
    useState<string | null>(null);
  const [selectedEdgeKey, setSelectedEdgeKey] =
    useState<string | null>(null);
  const nodes = canvas.nodes || [];
  const edges = canvas.edges || [];

  useEffect(() => {
    const element = viewportRef.current;
    if (!element) return;
    const measure = () => {
      const rect = element.getBoundingClientRect();
      setViewport(previous => {
        const width = Math.round(rect.width);
        const height = Math.round(rect.height);
        if (previous.width === width && previous.height === height) {
          return previous;
        }
        return { width, height };
      });
    };
    measure();
    if (typeof ResizeObserver === 'undefined') {
      window.addEventListener('resize', measure);
      return () => window.removeEventListener('resize', measure);
    }
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  // Ctrl/⌘ + wheel zooms; a plain wheel keeps native scrolling.
  useEffect(() => {
    const element = viewportRef.current;
    if (!element) return;
    const onWheel = (event: WheelEvent) => {
      if (!(event.ctrlKey || event.metaKey)) return;
      // Always stop the browser's page zoom, but never change the canvas
      // scale mid-gesture: the drag/marquee math snapshots the old scale.
      event.preventDefault();
      if (dragRef.current || marqueeRef.current || panRef.current) return;
      setZoom(previous => clampZoom(
        previous + (event.deltaY < 0 ? ZOOM_STEP : -ZOOM_STEP)));
    };
    element.addEventListener('wheel', onWheel, { passive: false });
    return () => element.removeEventListener('wheel', onWheel);
  }, []);

  const geometry = useMemo(
    () => nodeRects(nodes, viewport.width, viewport.height, positions, zoom),
    [nodes, positions, viewport.width, viewport.height, zoom]
  );
  const edgePaths = useMemo(
    () => buildEdgeGeometry(edges, geometry.rects),
    [edges, geometry.rects]
  );
  const selectedEdge = useMemo(
    () => (selectedEdgeKey
      ? edgePaths.find(edge => edge.key === selectedEdgeKey) ?? null
      : null),
    [edgePaths, selectedEdgeKey]
  );

  // A different canvas (or a changed edge set) invalidates the selection.
  useEffect(() => {
    setSelectedEdgeKey(null);
  }, [canvas]);

  // Obsidian-style edge editing: click a connection to select it, then
  // Delete/Backspace removes it. Escape clears the selection.
  useEffect(() => {
    if (!selectedEdgeKey) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setSelectedEdgeKey(null);
        return;
      }
      if (event.key !== 'Delete' && event.key !== 'Backspace') return;
      const target = event.target as HTMLElement | null;
      if (target?.closest('input, textarea, select, [contenteditable="true"]')) {
        return;
      }
      const edge = edgePaths.find(item => item.key === selectedEdgeKey);
      if (!edge) return;
      event.preventDefault();
      event.stopPropagation();
      onDeleteEdge?.(edge.edge);
      setSelectedEdgeKey(null);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [edgePaths, onDeleteEdge, selectedEdgeKey]);
  // Groups are backgrounds: paint them first so every card contained in one
  // still receives its own pointer events.
  const orderedNodes = useMemo(
    () => [...nodes].sort(
      (a, b) => Number(a.type !== 'group') - Number(b.type !== 'group')
    ),
    [nodes]
  );

  // One cell per persona: the first matching card in canvas order hosts it,
  // so two cards for one agent cannot mount two composers on one transcript.
  const expandedNodes = useMemo(() => {
    const hosts = new Map<string, ObsidianCanvasNode>();
    for (const node of nodes) {
      if (!node.is_agent) continue;
      const agentId = agentIdOf(node);
      if (!expandedChatIds.includes(agentId)) continue;
      if (!hosts.has(agentId)) hosts.set(agentId, node);
    }
    // The most recently expanded cell paints last, so side-by-side cells that
    // overlap still leave the newest composer on top and reachable.
    return [...hosts.values()].sort(
      (a, b) => expandedChatIds.indexOf(agentIdOf(a))
        - expandedChatIds.indexOf(agentIdOf(b)));
  }, [nodes, expandedChatIds]);

  // One DOM id per card. The first card for an agent keeps the stable
  // `spatial-interrogate-<agent>` id; later cards for the same agent append
  // their node id so two cards never share an element id.
  const interrogateIds = useMemo(() => {
    const seen = new Set<string>();
    const ids = new Map<string, string>();
    for (const node of nodes) {
      if (!node.is_agent) continue;
      const agentId = agentIdOf(node);
      const base = `spatial-interrogate-${domSafe(agentId)}`;
      if (!seen.has(agentId)) {
        ids.set(node.id, base);
        seen.add(agentId);
      } else {
        ids.set(node.id, `${base}-${domSafe(node.id)}`);
      }
    }
    return ids;
  }, [nodes]);

  // Open cells are laid out at their card, cascading only when a cell would
  // cover an already-open one, so every composer stays reachable when several
  // personas are interrogated at once.
  const placedCells = useMemo(() => {
    const placed: Array<{
      node: ObsidianCanvasNode;
      left: number;
      top: number;
      width: number;
      height: number;
    }> = [];
    for (const node of expandedNodes) {
      const rect = geometry.rects.get(node.id);
      if (!rect) continue;
      const width = Math.max(rect.width, 420);
      const height = Math.max(rect.height, 420);
      let left = rect.left;
      let top = rect.top;
      for (let attempt = 0; attempt < 16; attempt += 1) {
        const clashIndex = placed.findIndex(other => (
          left < other.left + other.width
          && left + width > other.left
          && top < other.top + other.height
          && top + height > other.top));
        if (clashIndex < 0) break;
        const other = placed[clashIndex];
        // Try the four sides of the cell we collide with and take the
        // smallest shift from this cell's card; a diagonal 28px cascade
        // walks far away before it clears a wide neighbour.
        const candidates = [
          { left: other.left - width - 8, top },
          { left: other.left + other.width + 8, top },
          { left, top: other.top - height - 8 },
          { left, top: other.top + other.height + 8 },
        ].map(candidate => ({
          left: Math.max(0, candidate.left),
          top: Math.max(0, candidate.top),
        }));
        const valid = candidates
          .filter(candidate => !placed.some(settled => (
            candidate.left < settled.left + settled.width
            && candidate.left + width > settled.left
            && candidate.top < settled.top + settled.height
            && candidate.top + height > settled.top)))
          .sort((a, b) => (
            Math.abs(a.left - rect.left) + Math.abs(a.top - rect.top)
            - Math.abs(b.left - rect.left) - Math.abs(b.top - rect.top)));
        if (valid.length === 0) {
          left += 28;
          top += 28;
        } else {
          left = valid[0].left;
          top = valid[0].top;
        }
      }
      placed.push({ node, left, top, width, height });
    }
    return placed;
  }, [expandedNodes, geometry]);

  // Open cells may extend past the authored layout; grow the scroll content
  // so they are never clipped by the viewport.
  const contentBounds = useMemo(() => {
    let width = geometry.contentWidth;
    let height = geometry.contentHeight;
    for (const cell of placedCells) {
      width = Math.max(width, cell.left + cell.width + VIEW_PADDING);
      height = Math.max(height, cell.top + cell.height + VIEW_PADDING);
    }
    return { width, height };
  }, [placedCells, geometry]);

  const zoomBy = (delta: number) => {
    setZoom(previous => clampZoom(previous + delta));
  };

  const selectCard = (
    node: ObsidianCanvasNode,
    additive: boolean
  ) => {
    setSelectedEdgeKey(null);
    const next = additive
      ? (selectedIds.includes(node.id)
          ? selectedIds.filter(id => id !== node.id)
          : [...selectedIds, node.id])
      : [node.id];
    onSelectionChange?.(next);
    onFocusNode?.(next.includes(node.id) ? node : null);
  };

  const startMarquee = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button === 0) setSelectedEdgeKey(null);
    const target = event.target as HTMLElement | null;
    const inControl = !!target?.closest(
      'button, a, input, textarea, select');
    const inCard = !!target?.closest('[data-node-id]');
    const inCell = !!target?.closest('[data-inline-chat-cell]');
    const middle = event.button === 1;
    // Middle-button drag pans anywhere on the canvas; a left-button drag on
    // empty background pans when the marquee tool is not armed.
    if (!inControl && !inCell && (middle
        || (!selectionMode && event.button === 0 && !inCard))) {
      const viewportElement = viewportRef.current;
      if (!viewportElement) return;
      panRef.current = {
        pointerId: event.pointerId,
        startClientX: event.clientX,
        startClientY: event.clientY,
        scrollLeft: viewportElement.scrollLeft,
        scrollTop: viewportElement.scrollTop,
        moved: false,
      };
      event.currentTarget.setPointerCapture(event.pointerId);
      event.preventDefault();
      return;
    }
    if (!selectionMode || event.button !== 0) return;
    if (inControl) return;
    const content = contentRef.current;
    if (!content) return;

    const bounds = content.getBoundingClientRect();
    const downNodeId = target?.closest('[data-node-id]')
      ?.getAttribute('data-node-id') ?? null;
    const downNode = downNodeId
      ? nodes.find(candidate => candidate.id === downNodeId)
      : undefined;
    const startX = event.clientX - bounds.left;
    const startY = event.clientY - bounds.top;
    marqueeRef.current = {
      pointerId: event.pointerId,
      startX,
      startY,
      currentX: startX,
      currentY: startY,
      additive: event.shiftKey || event.metaKey || event.ctrlKey,
      moved: false,
      // A group is a background, not a selectable card; pressing one and
      // dragging should still draw a marquee across its children.
      downNodeId: downNode && downNode.type !== 'group'
        ? downNode.id
        : null,
    };
    // The pointer capture below may retarget the click; the card's own click
    // must not apply the same toggle a second time.
    marqueeHandledClickRef.current = true;
    setMarquee({ left: startX, top: startY, width: 0, height: 0 });
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const moveMarquee = (event: ReactPointerEvent<HTMLDivElement>) => {
    const pan = panRef.current;
    if (pan && pan.pointerId === event.pointerId) {
      const viewportElement = viewportRef.current;
      if (!viewportElement) return;
      const dx = event.clientX - pan.startClientX;
      const dy = event.clientY - pan.startClientY;
      if (!pan.moved) {
        if (Math.hypot(dx, dy) < DRAG_THRESHOLD) return;
        pan.moved = true;
      }
      viewportElement.scrollLeft = pan.scrollLeft - dx;
      viewportElement.scrollTop = pan.scrollTop - dy;
      event.preventDefault();
      return;
    }
    const session = marqueeRef.current;
    if (!session || session.pointerId !== event.pointerId) return;
    const content = contentRef.current;
    if (!content) return;
    const bounds = content.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    session.currentX = x;
    session.currentY = y;
    if (!session.moved) {
      if (Math.hypot(x - session.startX, y - session.startY)
          < DRAG_THRESHOLD) {
        return;
      }
      session.moved = true;
    }
    event.preventDefault();
    setMarquee({
      left: Math.min(session.startX, x),
      top: Math.min(session.startY, y),
      width: Math.abs(x - session.startX),
      height: Math.abs(y - session.startY),
    });
  };

  const endMarquee = (event: ReactPointerEvent<HTMLDivElement>) => {
    const pan = panRef.current;
    if (pan && pan.pointerId === event.pointerId) {
      panRef.current = null;
      if (event.currentTarget.hasPointerCapture(event.pointerId)) {
        event.currentTarget.releasePointerCapture(event.pointerId);
      }
      return;
    }
    const session = marqueeRef.current;
    if (!session || session.pointerId !== event.pointerId) return;
    marqueeRef.current = null;
    setMarquee(null);

    const bounds: Rect = {
      left: Math.min(session.startX, session.currentX),
      top: Math.min(session.startY, session.currentY),
      width: Math.abs(session.currentX - session.startX),
      height: Math.abs(session.currentY - session.startY),
    };
    const hits = session.moved
      ? nodes.filter(node => {
          if (node.type === 'group') return false;
          const rect = geometry.rects.get(node.id);
          return !!rect && rectsIntersect(rect, bounds);
        })
      : [];
    const downNode = session.downNodeId
      ? nodes.find(node => node.id === session.downNodeId) ?? null
      : null;

    let next: string[];
    let focus: ObsidianCanvasNode | null = null;
    if (session.moved) {
      const hitIds = hits.map(node => node.id);
      next = session.additive
        ? Array.from(new Set([...selectedIds, ...hitIds]))
        : hitIds;
      focus = hits[0] ?? null;
    } else if (downNode) {
      next = session.additive
        ? (selectedIds.includes(downNode.id)
            ? selectedIds.filter(id => id !== downNode.id)
            : [...selectedIds, downNode.id])
        : [downNode.id];
      focus = next.includes(downNode.id) ? downNode : null;
    } else {
      next = session.additive ? [...selectedIds] : [];
      focus = session.additive
        ? nodes.find(node => selectedIds.includes(node.id)) ?? null
        : null;
    }

    onSelectionChange?.(next);
    onFocusNode?.(focus);
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    // Swallow the synthetic click that follows this pointerup.
    window.setTimeout(() => {
      marqueeHandledClickRef.current = false;
    }, 0);
  };

  const startDrag = (
    event: ReactPointerEvent<HTMLElement>,
    node: ObsidianCanvasNode
  ) => {
    if (event.button !== 0 || !onMoveNodes) return;
    if (selectionMode && !selectedIds.includes(node.id)) return;
    const target = event.target as HTMLElement | null;
    if (target?.closest('button, a, input, textarea, select')) return;
    const groupRect = geometry.rects.get(node.id);
    if (!groupRect) return;

    const carried = node.type === 'group'
      ? nodes.filter(candidate => {
          if (candidate.type === 'group') return false;
          const rect = geometry.rects.get(candidate.id);
          return !!rect && centerInside(rect, groupRect);
        })
      : [];
    let moving: ObsidianCanvasNode[];
    if (node.type === 'group') {
      moving = [node, ...carried];
    } else if (selectionMode && selectedIds.includes(node.id)) {
      // Drag-select is also group drag: every selected card keeps its offset.
      const selected = new Set(selectedIds);
      moving = nodes.filter(candidate => (
        candidate.type !== 'group' && selected.has(candidate.id)
      ));
      if (!moving.some(candidate => candidate.id === node.id)) {
        moving = [node, ...moving];
      }
    } else {
      moving = [node];
    }

    const origins = new Map<string, CanvasNodePosition>();
    let minDx = -Infinity;
    let minDy = -Infinity;
    for (const candidate of moving) {
      const rect = geometry.rects.get(candidate.id);
      if (!rect) continue;
      const override = positions[candidate.id];
      origins.set(candidate.id, {
        x: override?.x ?? candidate.x,
        y: override?.y ?? candidate.y,
        // Carry the size overrides through a drag; resizing and moving share
        // the same per-node record.
        width: override?.width,
        height: override?.height,
      });
      // Dragging may grow the scrollable content right and down, but no card
      // may disappear past the left or top edge where it cannot be grabbed.
      minDx = Math.max(minDx, -rect.left / geometry.scale);
      minDy = Math.max(minDy, -rect.top / geometry.scale);
    }
    if (origins.size === 0) return;

    dragRef.current = {
      pointerId: event.pointerId,
      startClientX: event.clientX,
      startClientY: event.clientY,
      scale: geometry.scale,
      moved: false,
      origins,
      minDx,
      minDy,
    };
    setDraggingIds(moving.map(candidate => candidate.id));
    event.currentTarget.setPointerCapture(event.pointerId);
    // A selected card stops the press here so the container does not start a
    // marquee under it.
    event.stopPropagation();
  };

  const moveDrag = (event: ReactPointerEvent<HTMLElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    const dx = event.clientX - drag.startClientX;
    const dy = event.clientY - drag.startClientY;
    if (!drag.moved) {
      if (Math.hypot(dx, dy) < DRAG_THRESHOLD) return;
      drag.moved = true;
    }
    const canvasDx = Math.max(dx / drag.scale, drag.minDx);
    const canvasDy = Math.max(dy / drag.scale, drag.minDy);
    const moves: Record<string, CanvasNodePosition> = {};
    drag.origins.forEach((origin, id) => {
      moves[id] = {
        ...origin,
        x: origin.x + canvasDx,
        y: origin.y + canvasDy,
      };
    });
    event.preventDefault();
    onMoveNodes?.(moves);
  };

  const endDrag = (event: ReactPointerEvent<HTMLElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    dragRef.current = null;
    setDraggingIds([]);
    if (drag.moved) {
      // The pointerup that ends a drag is followed by a click; swallow that
      // one click so dragging a card does not also open its chat.
      suppressClickRef.current = true;
      window.setTimeout(() => {
        suppressClickRef.current = false;
      }, 0);
    }
    const target = event.currentTarget;
    if (target.hasPointerCapture?.(event.pointerId)) {
      target.releasePointerCapture(event.pointerId);
    }
  };

  const startResize = (
    event: ReactPointerEvent<HTMLElement>,
    node: ObsidianCanvasNode
  ) => {
    if (event.button !== 0 || !onMoveNodes) return;
    const override = positions[node.id];
    resizeRef.current = {
      pointerId: event.pointerId,
      nodeId: node.id,
      startClientX: event.clientX,
      startClientY: event.clientY,
      scale: geometry.scale,
      x: override?.x ?? node.x,
      y: override?.y ?? node.y,
      width: override?.width ?? node.width,
      height: override?.height ?? node.height,
      moved: false,
    };
    setResizingId(node.id);
    // Keep the press away from the card's drag handler and the marquee.
    event.stopPropagation();
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const moveResize = (event: ReactPointerEvent<HTMLElement>) => {
    const session = resizeRef.current;
    if (!session || session.pointerId !== event.pointerId) return;
    const dx = (event.clientX - session.startClientX) / session.scale;
    const dy = (event.clientY - session.startClientY) / session.scale;
    if (!session.moved) {
      if (Math.hypot(dx, dy) < DRAG_THRESHOLD) return;
      session.moved = true;
    }
    let width = Math.max(MIN_NODE_WIDTH, Math.round(session.width + dx));
    let height = Math.max(MIN_NODE_HEIGHT, Math.round(session.height + dy));
    // Shift preserves the authored aspect ratio, like a design tool.
    if (event.shiftKey && session.width > 0 && session.height > 0) {
      const ratio = session.width / session.height;
      if (Math.abs(dx) >= Math.abs(dy)) {
        height = Math.max(MIN_NODE_HEIGHT, Math.round(width / ratio));
      } else {
        width = Math.max(MIN_NODE_WIDTH, Math.round(height * ratio));
      }
    }
    event.preventDefault();
    event.stopPropagation();
    onMoveNodes?.({
      [session.nodeId]: {
        x: session.x,
        y: session.y,
        width,
        height,
      },
    });
  };

  const endResize = (event: ReactPointerEvent<HTMLElement>) => {
    const session = resizeRef.current;
    if (!session || session.pointerId !== event.pointerId) return;
    resizeRef.current = null;
    setResizingId(null);
    if (session.moved) {
      // The pointerup is followed by a click; a resize must not open the
      // persona or add the card to a selection.
      suppressClickRef.current = true;
      window.setTimeout(() => {
        suppressClickRef.current = false;
      }, 0);
    }
    event.stopPropagation();
    const target = event.currentTarget;
    if (target.hasPointerCapture?.(event.pointerId)) {
      target.releasePointerCapture(event.pointerId);
    }
  };

  /** The agent card under a client point, excluding the connection source. */
  const agentAtPoint = (
    clientX: number,
    clientY: number,
    sourceId: string,
  ): ObsidianCanvasNode | null => {
    const element = document.elementFromPoint(clientX, clientY) as
      HTMLElement | null;
    const nodeId = element?.closest('[data-node-id]')
      ?.getAttribute('data-node-id');
    if (!nodeId) return null;
    const node = nodes.find(candidate => candidate.id === nodeId);
    return node && node.is_agent && node.id !== sourceId ? node : null;
  };

  const startConnection = (
    event: ReactPointerEvent<HTMLElement>,
    node: ObsidianCanvasNode,
    side: ObsidianCanvasSide,
  ) => {
    if (event.button !== 0 || !onCreateEdge || !node.is_agent) return;
    const rect = geometry.rects.get(node.id);
    if (!rect) return;
    const point = sidePoint(rect, side);
    const draft: ConnectionDraft = {
      pointerId: event.pointerId,
      fromNode: node.id,
      fromSide: side,
      startX: point.x,
      startY: point.y,
      x: point.x,
      y: point.y,
    };
    connectionRef.current = draft;
    setConnectionDraft(draft);
    setConnectTargetId(null);
    // Keep the press away from the card drag and the marquee.
    event.stopPropagation();
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const moveConnection = (event: ReactPointerEvent<HTMLElement>) => {
    const draft = connectionRef.current;
    if (!draft || draft.pointerId !== event.pointerId) return;
    const content = contentRef.current;
    if (!content) return;
    const bounds = content.getBoundingClientRect();
    const next: ConnectionDraft = {
      ...draft,
      x: event.clientX - bounds.left,
      y: event.clientY - bounds.top,
    };
    connectionRef.current = next;
    setConnectionDraft(next);
    setConnectTargetId(
      agentAtPoint(event.clientX, event.clientY, draft.fromNode)?.id ?? null);
    event.preventDefault();
    event.stopPropagation();
  };

  const endConnection = (event: ReactPointerEvent<HTMLElement>) => {
    const draft = connectionRef.current;
    if (!draft || draft.pointerId !== event.pointerId) return;
    connectionRef.current = null;
    setConnectionDraft(null);
    setConnectTargetId(null);
    const target = agentAtPoint(
      event.clientX, event.clientY, draft.fromNode);
    if (target) {
      const sourceRect = geometry.rects.get(draft.fromNode);
      const targetRect = geometry.rects.get(target.id);
      const toSide = sourceRect && targetRect
        ? nearestSides(sourceRect, targetRect)[1]
        : undefined;
      const already = (canvas.edges ?? EMPTY_EDGES).some(edge => (
        edge.fromNode === draft.fromNode && edge.toNode === target.id
      ));
      if (!already) {
        onCreateEdge?.({
          id: `edge-${draft.fromNode}-${target.id}-`
            + Date.now().toString(36),
          fromNode: draft.fromNode,
          fromSide: draft.fromSide,
          toNode: target.id,
          toSide,
          label: 'passesOutputTo',
        });
        // The pointerup is followed by a click; the connection gesture must
        // not also open the target's workspace.
        suppressClickRef.current = true;
        window.setTimeout(() => {
          suppressClickRef.current = false;
        }, 0);
      }
    }
    event.stopPropagation();
    const targetEl = event.currentTarget;
    if (targetEl.hasPointerCapture?.(event.pointerId)) {
      targetEl.releasePointerCapture(event.pointerId);
    }
  };

  if (nodes.length === 0) {
    return (
      <div
        id="workflow-spatial-view"
        className="absolute inset-0 flex min-h-[220px] flex-col items-center justify-center gap-2 text-center"
      >
        <Layers className="h-7 w-7 text-slate-700" />
        <p className="text-sm text-slate-400">This canvas has no nodes yet.</p>
        <p className="max-w-[280px] text-xs text-slate-600">
          Add agent cards or groups in Obsidian, save the canvas and reload.
        </p>
      </div>
    );
  }

  return (
    <div
      ref={viewportRef}
      id="workflow-spatial-view"
      aria-label="Obsidian canvas spatial layout"
      onPointerDown={startMarquee}
      onPointerMove={moveMarquee}
      onPointerUp={endMarquee}
      onPointerCancel={endMarquee}
      className={`absolute inset-0 overflow-auto bg-slate-950/40 ${
        selectionMode ? 'cursor-crosshair' : ''
      }`}
    >
      <div
        ref={contentRef}
        className="relative"
        style={{
          width: contentBounds.width,
          height: contentBounds.height,
          minWidth: '100%',
          minHeight: '100%',
        }}
      >
        <svg
          aria-hidden="true"
          className="pointer-events-none absolute inset-0"
          width={contentBounds.width}
          height={contentBounds.height}
          viewBox={`0 0 ${contentBounds.width} ${contentBounds.height}`}
          style={{ zIndex: 2 }}
        >
          <defs>
            <marker
              id="spatial-edge-arrow"
              viewBox="0 0 10 10"
              refX="9"
              refY="5"
              markerWidth="5"
              markerHeight="5"
              orient="auto-start-reverse"
            >
              <path d="M 0 0 L 10 5 L 0 10 z" fill="#38BDF8" />
            </marker>
          </defs>
          {edgePaths.map(edge => {
            const isSelected = edge.key === selectedEdgeKey;
            return (
              <g
                key={edge.key}
                data-spatial-edge={edge.key}
                data-spatial-edge-selected={isSelected ? 'true' : undefined}
              >
                {/* A wide transparent stroke is the click target; the visual
                    line stays thin and never intercepts card gestures. */}
                <path
                  d={edge.path}
                  fill="none"
                  stroke="transparent"
                  strokeWidth={14}
                  style={{ pointerEvents: 'stroke', cursor: 'pointer' }}
                  onPointerDown={event => event.stopPropagation()}
                  onClick={event => {
                    event.stopPropagation();
                    setSelectedEdgeKey(edge.key);
                  }}
                />
                <path
                  d={edge.path}
                  fill="none"
                  stroke={isSelected ? '#F0ABFC' : '#38BDF8'}
                  strokeWidth={isSelected ? 2.4 : 1.4}
                  strokeOpacity={isSelected ? 1 : 0.72}
                  markerEnd="url(#spatial-edge-arrow)"
                />
                {edge.label && !isSelected && (
                  <text
                    x={edge.labelX}
                    y={edge.labelY}
                    textAnchor="middle"
                    fontSize={9}
                    fill="#7DD3FC"
                    stroke="#020617"
                    strokeWidth={3}
                    paintOrder="stroke"
                    style={{ fontFamily: 'ui-monospace, monospace' }}
                  >
                    {edge.label}
                  </text>
                )}
                {isSelected && (
                  <g
                    data-spatial-edge-delete="true"
                    transform={`translate(${edge.labelX} ${edge.labelY})`}
                    style={{ pointerEvents: 'all', cursor: 'pointer' }}
                    onPointerDown={event => event.stopPropagation()}
                    onClick={event => {
                      event.stopPropagation();
                      onDeleteEdge?.(edge.edge);
                      setSelectedEdgeKey(null);
                    }}
                  >
                    <title>Delete connection</title>
                    <circle
                      r={7.5}
                      fill="#0F172A"
                      stroke="#F0ABFC"
                      strokeWidth={1.2}
                    />
                    <path
                      d="M -2.5 -2.5 L 2.5 2.5 M 2.5 -2.5 L -2.5 2.5"
                      stroke="#F0ABFC"
                      strokeWidth={1.4}
                      strokeLinecap="round"
                    />
                  </g>
                )}
              </g>
            );
          })}
          {connectionDraft && (
            <g data-connection-draft="true">
              <path
                d={connectionPreviewPath(connectionDraft)}
                fill="none"
                stroke="#E879F9"
                strokeWidth={1.6}
                strokeDasharray="6 4"
                strokeOpacity={0.9}
              />
              <circle
                cx={connectionDraft.x}
                cy={connectionDraft.y}
                r={4}
                fill="#E879F9"
                fillOpacity={0.9}
              />
            </g>
          )}
        </svg>

        {orderedNodes.map(node => {
          const rect = geometry.rects.get(node.id);
          if (!rect) return null;
          const agentId = node.is_agent ? agentIdOf(node) : '';
          return (
            <NodeCard
              key={node.id}
              node={node}
              rect={rect}
              selected={selectedIds.includes(node.id)}
              selectionMode={selectionMode}
              chatOpen={!!agentId && openChatIds.includes(agentId)}
              expanded={!!agentId && expandedChatIds.includes(agentId)}
              interrogateId={interrogateIds.get(node.id)
                ?? `spatial-interrogate-${domSafe(agentId)}`}
              dragging={draggingIds.includes(node.id)}
              resizing={resizingId === node.id}
              resizable={!!onMoveNodes}
              connectable={!!onCreateEdge && !!node.is_agent}
              connectionTarget={connectTargetId === node.id}
              onSelect={event => {
                if (suppressClickRef.current || marqueeHandledClickRef.current) {
                  return;
                }
                const additive = event.shiftKey
                  || event.metaKey
                  || event.ctrlKey;
                selectCard(node, additive);
                // A plain click on a persona card opens its integrated
                // workspace; a modifier click only extends the selection.
                if (!additive && node.is_agent) onOpenAgent?.(node);
              }}
              onInterrogate={() => onInterrogate(node)}
              onPointerDown={event => startDrag(event, node)}
              onPointerMove={moveDrag}
              onPointerUp={endDrag}
              onPointerCancel={endDrag}
              onResizeStart={event => startResize(event, node)}
              onResizeMove={moveResize}
              onResizeUp={endResize}
              onResizeCancel={endResize}
              onConnectStart={(event, side) => startConnection(event, node, side)}
              onConnectMove={moveConnection}
              onConnectUp={endConnection}
              onConnectCancel={endConnection}
            />
          );
        })}

        {placedCells.map(cell => {
          const { node, left, top, width, height } = cell;
          const agentId = agentIdOf(node);
          return (
            <section
              key={`cell-${node.id}`}
              id={`spatial-inline-cell-${domSafe(agentId)}`}
              data-inline-chat-cell="true"
              data-agent-id={agentId}
              style={{
                left,
                top,
                width,
                height,
                zIndex: 40,
              }}
              className="absolute flex flex-col overflow-hidden rounded-xl border border-fuchsia-500/50 bg-slate-900 shadow-2xl shadow-fuchsia-950/40"
            >
              <header className="flex shrink-0 items-center gap-1.5 border-b border-slate-800 px-2 py-1">
                <span className="min-w-0 truncate text-[10px] font-semibold text-white">
                  {node.label || agentId}
                </span>
                {node.model && (
                  <span className="shrink-0 rounded-full border border-sky-500/25 bg-sky-500/10 px-1.5 py-0.5 text-[8px] font-mono text-sky-300">
                    {node.model}
                  </span>
                )}
                {node.pipeline && (
                  <span className="shrink-0 rounded-full border border-fuchsia-500/25 bg-fuchsia-500/10 px-1.5 py-0.5 text-[8px] font-mono text-fuchsia-300">
                    {node.pipeline}
                  </span>
                )}
                <button
                  type="button"
                  id={`spatial-inline-minimize-${domSafe(agentId)}`}
                  onClick={event => {
                    event.stopPropagation();
                    onCloseChat?.(node);
                  }}
                  className="ml-auto flex h-5 shrink-0 items-center gap-1 rounded border border-slate-700 bg-slate-800 px-1.5 text-[8px] font-semibold text-slate-300 transition-colors hover:bg-slate-700 hover:text-white"
                >
                  Minimize
                </button>
              </header>
              <div className="min-h-0 flex-1 p-2">
                {renderChatCell?.(node)}
              </div>
            </section>
          );
        })}

        {marquee && (
          <div
            id="spatial-marquee"
            aria-hidden="true"
            className="pointer-events-none absolute rounded-sm border border-fuchsia-400/80 bg-fuchsia-500/15 shadow-[0_0_0_1px_rgba(217,70,239,0.25)]"
            style={{
              left: marquee.left,
              top: marquee.top,
              width: marquee.width,
              height: marquee.height,
              zIndex: 6,
            }}
          />
        )}

        <div
          id="spatial-fit-status"
          className="pointer-events-none absolute bottom-3 left-3 rounded-md border border-slate-700/70 bg-slate-950/85 px-2 py-1 text-[9px] font-mono text-slate-400"
          style={{ zIndex: 4 }}
        >
          {nodes.length} nodes · {edges.length}{' '}
          {edges.length === 1 ? 'edge' : 'edges'}
          {selectedEdge ? ' · connection selected (Delete removes)' : ''}
          {' · '}{Math.round(geometry.scale * 100)}% fit
        </div>
      </div>

      <div
        id="spatial-zoom-controls"
        className="sticky bottom-2 z-[45] ml-auto mr-3 mt-2 flex w-fit items-center gap-1 rounded-lg border border-slate-700 bg-slate-950/90 px-1.5 py-1 text-[9px] font-mono text-slate-400"
      >
        <button
          type="button"
          id="spatial-zoom-out"
          onClick={() => zoomBy(-ZOOM_STEP)}
          title="Zoom out"
          className="rounded px-1.5 py-0.5 hover:bg-slate-800 hover:text-white"
        >
          −
        </button>
        <span id="spatial-zoom-label" className="min-w-[42px] text-center">
          {Math.round(zoom * 100)}%
        </span>
        <button
          type="button"
          id="spatial-zoom-in"
          onClick={() => zoomBy(ZOOM_STEP)}
          title="Zoom in"
          className="rounded px-1.5 py-0.5 hover:bg-slate-800 hover:text-white"
        >
          +
        </button>
        <button
          type="button"
          id="spatial-zoom-reset"
          onClick={() => setZoom(1)}
          title="Fit the authored layout (100%)"
          className="ml-1 rounded px-1.5 py-0.5 hover:bg-slate-800 hover:text-white"
        >
          fit
        </button>
      </div>
    </div>
  );
}
