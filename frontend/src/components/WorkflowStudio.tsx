import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { CSSProperties, PointerEvent as ReactPointerEvent } from 'react';
import {
  Activity,
  AlertCircle,
  ArrowRight,
  Check,
  Copy,
  FolderTree,
  FlaskConical,
  GripHorizontal,
  GripVertical,
  LayoutGrid,
  Layers,
  Maximize2,
  Minimize2,
  MousePointer2,
  Network,
  PanelRight,
  RefreshCw,
  RotateCcw,
  User,
  X,
  type LucideIcon,
} from 'lucide-react';

import {
  api,
  type CanvasChatMessage,
  type ObsidianCanvasNode,
  type ObsidianCanvasResponse,
  type ObsidianCanvasSummary,
} from '../api';
import WorkflowAgentInspector from './WorkflowAgentInspector';
import AgentWorkspace from './AgentWorkspace';
import ExperimentConsole from './ExperimentConsole';
import DeliberationMonitor from './DeliberationMonitor';
import AgentWorkspaceTabs from './AgentWorkspaceTabs';
import SpatialBroadcastControls from './SpatialBroadcastControls';
import CanvasAgentChatOverlay, {
  type AgentChatBroadcast,
} from './CanvasAgentChatOverlay';
import type { AgentPromptSaved } from './AgentPromptEditor';
import CanvasSpatialView, {
  type CanvasNodePosition,
} from './CanvasSpatialView';
import { domSafe } from './domSafe';
import {
  generatePyvisHtml,
  type GraphEdgeData,
  type GraphNodeData,
} from '../graph/vis';

export interface WorkflowStudioProps {
  user: string;
  project: string;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
}

/** Posted by the Talos Vis.js iframe when a node is clicked; the studio uses
 *  it to focus the inspector on that agent. */
const WORKFLOW_NODE_MESSAGE = 'TALOS_WORKFLOW_NODE_SELECTED';

/** The two studio panes are separately sized. The inspector keeps a readable
 *  minimum and the canvas always keeps room to show the graph; the stage
 *  height is shared because both panes are two views of the same pipeline. */
const INSPECTOR_DEFAULT_WIDTH = 380;
const INSPECTOR_MIN_WIDTH = 300;
const CANVAS_MIN_WIDTH = 460;
const STAGE_MIN_HEIGHT = 420;
const STAGE_MAX_MARGIN = 140;

/** Open conversations belong to the workspace tabs: each opened persona's
 *  integrated workspace stays mounted, and the strip above the stage switches
 *  which one is visible. ``null`` means the spatial canvas. */
const EMPTY_CANVAS_POSITIONS: Record<string, CanvasNodePosition> = {};

const NOTE_TEMPLATE = `---
type: agent-workflow-node
agent_id: analyst_agent_01
pipeline: deliberative_triangulation
title: Source Analyst
model: claude-3-5-sonnet
outputs:
  - "[[synthesizer_agent_03]]"
---
Describe the agent's task and the exact system prompt it should receive.`;

interface LoadedGraph {
  nodes: GraphNodeData[];
  edges: GraphEdgeData[];
}

type CanvasViewMode = 'rdf' | 'spatial';

/** A spatial file card becomes a chat persona only when its note was typed
 *  ``agent-workflow-node``; the canvas node id and the agent id can differ. */
function canvasAgentFromNode(node: ObsidianCanvasNode): GraphNodeData | null {
  if (!node.is_agent) return null;
  const id = node.agent_id || node.id;
  if (!id) return null;
  return {
    id,
    label: node.label || id,
    type: 'talos:AgentNode',
    model: node.model,
    pipeline: node.pipeline,
    systemPrompt: node.systemPrompt,
  };
}

function Stat({
  icon: Icon,
  label,
  value,
}: {
  icon: LucideIcon;
  label: string;
  value: string | number;
}) {
  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-3 flex items-center gap-3">
      <div className="w-8 h-8 rounded-lg bg-fuchsia-500/10 border border-fuchsia-500/20 flex items-center justify-center shrink-0">
        <Icon className="w-4 h-4 text-fuchsia-400" />
      </div>
      <div className="min-w-0">
        <div className="text-[10px] uppercase tracking-wider text-slate-500 font-mono">{label}</div>
        <div className="text-sm font-semibold text-white truncate">{value}</div>
      </div>
    </div>
  );
}

function NoteTemplate({ onCopy, copied }: { onCopy: () => void; copied: boolean }) {
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between gap-3">
        <span className="text-[11px] uppercase tracking-wider text-slate-500 font-mono">Note template</span>
        <button
          type="button"
          onClick={onCopy}
          className="flex items-center gap-1.5 text-[11px] font-medium text-slate-300 hover:text-white bg-slate-800 hover:bg-slate-700 border border-slate-700/60 px-2 py-1 rounded-md transition-colors cursor-pointer"
        >
          {copied ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <pre className="rounded-lg bg-slate-950 border border-slate-800 p-3 text-[11px] leading-relaxed text-slate-300 font-mono whitespace-pre-wrap break-words max-h-64 overflow-y-auto">
        {NOTE_TEMPLATE}
      </pre>
    </div>
  );
}

export default function WorkflowStudio({ user, project, onLog }: WorkflowStudioProps) {
  const [graph, setGraph] = useState<LoadedGraph | null>(null);
  const [selected, setSelected] = useState<GraphNodeData | null>(null);
  const [view, setView] = useState<'prompt' | 'chat'>('prompt');
  // The agent chat collapses to a rail; the canvas takes back its width.
  const [isChatMinimized, setIsChatMinimized] = useState<boolean>(false);
  const [chats, setChats] = useState<Record<string, CanvasChatMessage[]>>({});
  const [canvasView, setCanvasView] = useState<CanvasViewMode>('rdf');
  const [experimentOpen, setExperimentOpen] = useState(false);
  // The monitor mounts on first open and is then hidden rather than
  // unmounted, so collapsing the panel never aborts a live run.
  const [deliberationOpen, setDeliberationOpen] = useState(false);
  const [deliberationMounted, setDeliberationMounted] = useState(false);
  const [canvases, setCanvases] = useState<ObsidianCanvasSummary[]>([]);
  const [canvasPath, setCanvasPath] = useState<string>('');
  const [spatialCanvas, setSpatialCanvas] =
    useState<ObsidianCanvasResponse | null>(null);
  const [canvasError, setCanvasError] = useState<string | null>(null);
  const [isCanvasLoading, setIsCanvasLoading] = useState<boolean>(false);
  // One integrated workspace per agent id. Every opened workspace stays
  // mounted (the inactive ones hidden) so a reply keeps streaming, a draft
  // survives a tab switch and a pending pause can still be resumed.
  const [openWorkspaces, setOpenWorkspaces] = useState<string[]>([]);
  // Inline cells are a spatial-view surface, independent of the tab
  // workspaces: several personas can be interrogated side by side without
  // leaving the canvas.
  const [expandedCells, setExpandedCells] = useState<string[]>([]);
  // Which persona's workspace is visible; ``null`` shows the spatial canvas.
  // Deliberately not ``selected``/``spatialFocusedId``: an empty-canvas
  // click clears those and must not close a workspace.
  const [workspaceAgentId, setWorkspaceAgentId] = useState<string | null>(null);
  // Bumped by Reload vault so every private-log dashboard re-reads its runs.
  const [privateRefreshSeq, setPrivateRefreshSeq] = useState(0);
  // The last recorded message, fanned out to every open workspace. The id
  // makes one recording exactly one send per workspace, even across renders.
  const [broadcast, setBroadcast] = useState<AgentChatBroadcast | null>(null);
  const broadcastSeqRef = useRef(0);
  // One position map per .canvas path. Dragging rearranges the browser view
  // only; the file on disk and its authored coordinates stay untouched.
  const [canvasPositions, setCanvasPositions] = useState<
    Record<string, Record<string, CanvasNodePosition>>
  >({});
  // The selection tool and its inspector are explicit commands, not a side
  // effect of every hover: the user arms marquee mode, then opens the
  // sub-dashboard for the cards currently selected.
  const [spatialSelectionMode, setSpatialSelectionMode] =
    useState<boolean>(false);
  const [spatialSelected, setSpatialSelected] = useState<string[]>([]);
  const [spatialFocusedId, setSpatialFocusedId] =
    useState<string | null>(null);
  const [spatialInspectorOpen, setSpatialInspectorOpen] =
    useState<boolean>(false);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [copied, setCopied] = useState<boolean>(false);
  const [inspectorWidth, setInspectorWidth] = useState<number>(
    INSPECTOR_DEFAULT_WIDTH,
  );
  // ``null`` keeps the responsive default; the first height drag pins the
  // px size it started from, so the stage never jumps under the cursor.
  const [stageHeight, setStageHeight] = useState<number | null>(null);
  const [resizeMode, setResizeMode] = useState<'width' | 'height' | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const iframeRef = useRef<HTMLIFrameElement | null>(null);
  const resizeRef = useRef<{
    pointerId: number;
    mode: 'width' | 'height';
    startX: number;
    startY: number;
    startWidth: number;
    startHeight: number;
  } | null>(null);
  const requestIdRef = useRef<number>(0);
  const canvasRequestIdRef = useRef<number>(0);
  const onLogRef = useRef(onLog);

  useEffect(() => {
    onLogRef.current = onLog;
  }, [onLog]);

  const load = useCallback(async () => {
    if (!user || !project) {
      setError('Choose a user and project before loading the workflow vault.');
      return;
    }
    const requestId = ++requestIdRef.current;
    setIsLoading(true);
    setError(null);
    try {
      const res = await api.workflowGraph(user, project);
      if (requestId !== requestIdRef.current) return;
      if (!res.ok) {
        throw new Error(res.error || 'The workflow vault could not be read.');
      }
      const nodes: GraphNodeData[] = res.nodes.map(node => ({
        id: node.id,
        label: node.label,
        type: 'talos:AgentNode',
        pipeline: node.pipeline,
        model: node.model,
        systemPrompt: node.systemPrompt,
      }));
      const edges: GraphEdgeData[] = res.edges.map(edge => ({
        source: edge.from,
        target: edge.to,
        label: edge.label,
        type: 'talos:passesOutputTo',
      }));
      setGraph({ nodes, edges });
      setSelected(prev => {
        const keep = prev ? nodes.find(node => node.id === prev.id) : undefined;
        return keep ?? nodes[0] ?? null;
      });
      const agentWord = nodes.length === 1 ? 'agent' : 'agents';
      const edgeWord = edges.length === 1 ? 'edge' : 'edges';
      onLogRef.current?.(
        `Workflow vault loaded: ${nodes.length} ${agentWord}, ${edges.length} data-flow ${edgeWord}.`
      );
    } catch (err) {
      if (requestId !== requestIdRef.current) return;
      const message = err instanceof Error ? err.message : String(err);
      setError(message);
      onLogRef.current?.(`Workflow vault load failed: ${message}`, 'warn');
    } finally {
      if (requestId === requestIdRef.current) setIsLoading(false);
    }
  }, [user, project]);

  /** Read the canvas picker and then the chosen layout. Graph loading and
   *  spatial loading fail independently: a broken canvas must not hide a
   *  healthy RDF pipeline, and an empty RDF graph must not hide a canvas. */
  const loadSpatialCanvas = useCallback(async (requestedPath?: string) => {
    if (!user || !project) {
      setCanvasError('Choose a user and project before loading a canvas.');
      return;
    }
    const requestId = ++canvasRequestIdRef.current;
    setIsCanvasLoading(true);
    setCanvasError(null);
    setSpatialCanvas(null);
    try {
      const list = await api.obsidianCanvases(user, project);
      if (requestId !== canvasRequestIdRef.current) return;
      if (!list.ok) {
        throw new Error(list.error || 'The canvas folder could not be read.');
      }
      const entries = list.canvases ?? [];
      setCanvases(entries);
      const wanted = (requestedPath || '').trim();
      // A broken canvas should not become the default just because its path
      // sorts first; only an explicit pick may open it for its error.
      const chosen = entries.find(entry => entry.path === wanted)
        ?? entries.find(entry => !entry.error)
        ?? entries[0]
        ?? null;
      setCanvasPath(chosen?.path ?? '');
      if (!chosen) {
        onLogRef.current?.('No Obsidian .canvas layouts found in the vault.');
        return;
      }
      // The listing already parsed every canvas, so its summary carries the
      // user-facing "Invalid canvas: …" wording. Serve would repeat the raw
      // parser message with an absolute path; prefer the summary.
      if (chosen.error) throw new Error(chosen.error);

      const layout = await api.obsidianCanvas(user, project, chosen.path);
      if (requestId !== canvasRequestIdRef.current) return;
      if (!layout.ok) {
        throw new Error(layout.error || 'The canvas layout could not be read.');
      }
      const nodes = layout.nodes ?? [];
      const edges = layout.edges ?? [];
      setSpatialCanvas(layout);
      // A reload may have removed cards; a stale id would keep an inspector
      // pointed at a note that is no longer on this canvas.
      const nodeIds = new Set(nodes.map(node => node.id));
      setSpatialSelected(previous => previous.filter(id => nodeIds.has(id)));
      setSpatialFocusedId(previous => (
        previous && nodeIds.has(previous) ? previous : null
      ));
      // A reload may have removed an agent; its workspace cannot outlive it.
      const agentIds = new Set(
        nodes
          .filter(node => node.is_agent)
          .map(node => node.agent_id || node.id),
      );
      setOpenWorkspaces(previous => previous.filter(id => agentIds.has(id)));
      setExpandedCells(previous => previous.filter(id => agentIds.has(id)));
      setWorkspaceAgentId(previous => (
        previous && agentIds.has(previous) ? previous : null
      ));
      const nodeWord = nodes.length === 1 ? 'node' : 'nodes';
      const edgeWord = edges.length === 1 ? 'edge' : 'edges';
      onLogRef.current?.(
        `Obsidian canvas '${layout.canvas_name || chosen.name}' loaded: `
        + `${nodes.length} ${nodeWord}, ${edges.length} ${edgeWord}.`
      );
    } catch (err) {
      if (requestId !== canvasRequestIdRef.current) return;
      const message = err instanceof Error ? err.message : String(err);
      setCanvasError(message);
      onLogRef.current?.(`Obsidian canvas load failed: ${message}`, 'warn');
    } finally {
      if (requestId === canvasRequestIdRef.current) setIsCanvasLoading(false);
    }
  }, [user, project]);

  // A different user or project is a different vault: drop the old canvas
  // before the new request, so a failure cannot leave stale agents on screen.
  useEffect(() => {
    setGraph(null);
    setSelected(null);
    setError(null);
    // A different vault defines different personas: their transcripts do not
    // carry over, and the inspector is the right first surface again.
    setView('prompt');
    setChats({});
    setCanvasView('rdf');
    setCanvases([]);
    setCanvasPath('');
    setSpatialCanvas(null);
    setCanvasError(null);
    setCanvasPositions({});
    setOpenWorkspaces([]);
    setExpandedCells([]);
    setWorkspaceAgentId(null);
    setSpatialSelectionMode(false);
    setSpatialSelected([]);
    setSpatialFocusedId(null);
    setSpatialInspectorOpen(false);
    setIsFullscreen(false);
    setIsChatMinimized(false);
    void load();
    void loadSpatialCanvas();
  }, [load, loadSpatialCanvas]);

  // A new view or a different agent always starts expanded: a minimized
  // window must not strand the next note behind the rail.
  useEffect(() => {
    setIsChatMinimized(false);
  }, [view, selected?.id]);

  // A click in the Talos graph carries the full raw node, including its
  // system prompt. A note without a body has no persona to run; keep the
  // inspector visible instead of opening an empty chat that can only fail.
  const handleGraphNodeSelect = useCallback((node: GraphNodeData) => {
    setSelected(node);
    if (!String(node.systemPrompt ?? '').trim()) setView('prompt');
  }, []);

  // Only accept selections posted by this screen's own iframe. The shared
  // renderer carries the full raw node, including its system prompt.
  useEffect(() => {
    const onMessage = (event: MessageEvent) => {
      const source = iframeRef.current?.contentWindow;
      if (!source || event.source !== source || !event.data) return;

      // Escape pressed while the graph has focus cannot reach this window's
      // keydown listener; the iframe forwards it so full screen has the same
      // exit gesture from either side of the frame boundary.
      if (event.data.type === 'TALOS_ESCAPE') {
        setIsFullscreen(false);
        return;
      }
      if (event.data.type !== WORKFLOW_NODE_MESSAGE) return;

      const node = event.data.node as GraphNodeData | undefined;
      if (!node || typeof node.id !== 'string') return;
      handleGraphNodeSelect(node);
    };
    window.addEventListener('message', onMessage);
    return () => window.removeEventListener('message', onMessage);
  }, [handleGraphNodeSelect]);

  const graphHtml = useMemo(() => {
    if (!graph || graph.nodes.length === 0) return '';
    return generatePyvisHtml(
      graph.nodes, graph.edges, WORKFLOW_NODE_MESSAGE, true);
  }, [graph]);

  const pipelines = useMemo(() => {
    const names = new Set<string>();
    for (const node of graph?.nodes ?? []) names.add(node.pipeline || 'default');
    return Array.from(names).sort();
  }, [graph]);

  const spatialNodes = spatialCanvas?.nodes ?? [];
  const spatialEdges = spatialCanvas?.edges ?? [];
  const spatialAgents = useMemo(() => {
    const agents = new Map<string, GraphNodeData>();
    for (const node of spatialCanvas?.nodes ?? []) {
      const agent = canvasAgentFromNode(node);
      if (agent) agents.set(agent.id, agent);
    }
    return agents;
  }, [spatialCanvas]);
  const spatialPipelines = useMemo(() => {
    const names = new Set<string>();
    for (const agent of spatialAgents.values()) {
      names.add(agent.pipeline || 'default');
    }
    return Array.from(names).sort();
  }, [spatialAgents]);
  const activeCanvasPositions = canvasPath
    ? canvasPositions[canvasPath] ?? EMPTY_CANVAS_POSITIONS
    : EMPTY_CANVAS_POSITIONS;
  const hasCanvasMoves = Object.keys(activeCanvasPositions).length > 0;
  const spatialFocusedNode = spatialFocusedId
    ? spatialNodes.find(node => node.id === spatialFocusedId) ?? null
    : null;
  const spatialFocusedAgent = spatialFocusedNode
    ? canvasAgentFromNode(spatialFocusedNode)
    : null;
  const spatialSelectedNodes = spatialSelected
    .map(id => spatialNodes.find(node => node.id === id))
    .filter((node): node is ObsidianCanvasNode => !!node);
  const hasGraph = !!graph && graph.nodes.length > 0;
  const canFullscreen = canvasView === 'rdf' ? hasGraph : !!spatialCanvas;

  const focusSpatialNode = (node: ObsidianCanvasNode | null) => {
    setSpatialFocusedId(node?.id ?? null);
    if (!node) {
      setSelected(null);
      return;
    }
    const agent = canvasAgentFromNode(node);
    if (agent) {
      setSelected(agent);
      return;
    }
    // A group/text/file card has no persona: keep the inspector on the
    // prompt side and let the summary above it describe what was selected.
    setSelected(null);
    setView('prompt');
  };

  const clearSpatialSelection = () => {
    setSpatialSelected([]);
    setSpatialFocusedId(null);
    setSelected(null);
  };

  const moveSpatialNodes = (moves: Record<string, CanvasNodePosition>) => {
    if (!canvasPath) return;
    setCanvasPositions(previous => ({
      ...previous,
      [canvasPath]: {
        ...(previous[canvasPath] ?? {}),
        ...moves,
      },
    }));
  };

  /** A saved prompt is the same note the graph and canvas were built from.
   *  Replace every local copy so the open chat cells, the inspector and the
   *  spatial card preview agree without a full vault reload. */
  const applyAgentPrompt = useCallback((agentId: string, prompt: string) => {
    setGraph(previous => previous && {
      ...previous,
      nodes: previous.nodes.map(node => (
        node.id === agentId ? { ...node, systemPrompt: prompt } : node
      )),
    });
    setSelected(previous => (
      previous && previous.id === agentId
        ? { ...previous, systemPrompt: prompt }
        : previous
    ));
    setSpatialCanvas(previous => previous && {
      ...previous,
      nodes: (previous.nodes ?? []).map(node => (
        node.is_agent && (node.agent_id || node.id) === agentId
          ? { ...node, systemPrompt: prompt }
          : node
      )),
    });
  }, []);

  const saveAgentPrompt = useCallback(async (
    agentId: string,
    prompt: string,
  ) => {
    const res = await api.saveAgentPrompt(user, project, agentId, prompt);
    if (!res.ok) {
      throw new Error(res.error || 'The prompt could not be saved.');
    }
    const saved = res.system_prompt ?? prompt;
    applyAgentPrompt(agentId, saved);
    onLogRef.current?.(
      `Saved ${agentId}'s prompt to ${res.note_path || 'its vault note'}.`
    );
  }, [applyAgentPrompt, user, project]);

  const resetSpatialLayout = () => {
    if (!canvasPath) return;
    setCanvasPositions(previous => {
      if (!previous[canvasPath]) return previous;
      const next = { ...previous };
      delete next[canvasPath];
      return next;
    });
  };

  /** A saved persona note replaces the local copies the card, the workspace
   *  header and the next message read. The server re-reads the note for every
   *  turn, so the prompt itself needs no push into the chat cell. */
  const applyAgentNote = useCallback((agentId: string, note: AgentPromptSaved) => {
    const patch = <T extends { systemPrompt?: string; model?: string }>(
      node: T,
    ): T => ({
      ...node,
      systemPrompt: note.systemPrompt,
      ...(note.model ? { model: note.model } : {}),
    });
    setGraph(previous => previous && {
      ...previous,
      nodes: previous.nodes.map(node => (
        node.id === agentId ? patch(node) : node
      )),
    });
    setSelected(previous => (
      previous && previous.id === agentId ? patch(previous) : previous
    ));
    setSpatialCanvas(previous => previous && {
      ...previous,
      nodes: (previous.nodes ?? []).map(node => (
        node.is_agent && (node.agent_id || node.id) === agentId
          ? patch(node)
          : node
      )),
    });
  }, []);

  /** Interrogate and a plain agent-card click both land here: open (or bring
   *  forward) the persona's integrated workspace. No floating modal, and no
   *  navigation away from the tabbed workspace model. */
  const openAgentWorkspace = (node: ObsidianCanvasNode) => {
    const agent = canvasAgentFromNode(node);
    if (!agent) return;
    focusSpatialNode(node);
    setOpenWorkspaces(previous => (
      previous.includes(agent.id) ? previous : [...previous, agent.id]
    ));
    setWorkspaceAgentId(agent.id);
  };

  /** Inline interrogation: open or close this persona's cell on the canvas.
   *  The transcript is the same `chats[agentId]` the tab workspace uses, but
   *  the stage renders one surface or the other, never both. */
  const toggleInlineCell = (node: ObsidianCanvasNode) => {
    const agent = canvasAgentFromNode(node);
    if (!agent) return;
    focusSpatialNode(node);
    setChats(previous => (
      previous[agent.id] ? previous : { ...previous, [agent.id]: [] }
    ));
    setExpandedCells(previous => (
      previous.includes(agent.id)
        ? previous.filter(id => id !== agent.id)
        : [...previous, agent.id]
    ));
  };

  const closeInlineCell = (node: ObsidianCanvasNode) => {
    const agent = canvasAgentFromNode(node);
    if (!agent) return;
    setExpandedCells(previous => previous.filter(id => id !== agent.id));
  };

  /** Persona-tab selection. ``null`` is the Canvas tab; any other id opens the
   *  workspace if it has never been opened, so its chat mounts once and then
   *  stays mounted while other tabs are visible. */
  const selectAgentWorkspace = (agentId: string | null) => {
    if (!agentId) {
      setWorkspaceAgentId(null);
      return;
    }
    const node = spatialNodes.find(candidate => (
      candidate.is_agent && (candidate.agent_id || candidate.id) === agentId
    ));
    if (node) focusSpatialNode(node);
    setOpenWorkspaces(previous => (
      previous.includes(agentId) ? previous : [...previous, agentId]
    ));
    setWorkspaceAgentId(agentId);
  };

  /** One recording, one turn per open workspace: every mounted overlay takes
   *  the same `{id, text}` exactly once and queues it if it is still
   *  streaming. */
  const broadcastToOpenWorkspaces = (text: string) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    if (openWorkspaces.length === 0) {
      onLogRef.current?.(
        'Broadcast dropped: no open agent workspaces.', 'warn');
      return;
    }
    broadcastSeqRef.current += 1;
    setBroadcast({ id: broadcastSeqRef.current, text: trimmed });
    onLogRef.current?.(
      `Broadcast to ${openWorkspaces.length} active agent(s): ${trimmed.slice(0, 80)}`,
    );
  };

  const chooseCanvas = (path: string) => {
    setCanvasPath(path);
    setSpatialSelected([]);
    setSpatialFocusedId(null);
    void loadSpatialCanvas(path);
  };

  const switchCanvasView = (mode: CanvasViewMode) => {
    setCanvasView(mode);
    if (mode === 'spatial' && !spatialCanvas && !isCanvasLoading) {
      void loadSpatialCanvas(canvasPath);
    }
  };

  const copyTemplate = async () => {
    try {
      await navigator.clipboard.writeText(NOTE_TEMPLATE);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      onLogRef.current?.('Clipboard unavailable — select the template text directly.', 'warn');
    }
  };

  useEffect(() => {
    if (!isFullscreen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setIsFullscreen(false);
    };
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      document.body.style.overflow = previousOverflow;
    };
  }, [isFullscreen]);

  const beginResize = (
    mode: 'width' | 'height',
    event: ReactPointerEvent<HTMLDivElement>,
  ) => {
    if (event.button !== 0) return;
    const stage = stageRef.current;
    if (!stage) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    resizeRef.current = {
      pointerId: event.pointerId,
      mode,
      startX: event.clientX,
      startY: event.clientY,
      startWidth: inspectorWidth,
      // Measure the stage, not the JSX fallback, so a drag that begins on
      // the responsive default does not jump to an arbitrary px height.
      startHeight: stage.getBoundingClientRect().height,
    };
    setResizeMode(mode);
  };

  const moveResize = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = resizeRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    if (drag.mode === 'width') {
      const stageWidth = stageRef.current?.getBoundingClientRect().width ?? 0;
      const maxWidth = Math.max(
        INSPECTOR_MIN_WIDTH, stageWidth - CANVAS_MIN_WIDTH);
      const next = drag.startWidth - (event.clientX - drag.startX);
      setInspectorWidth(Math.round(
        Math.min(maxWidth, Math.max(INSPECTOR_MIN_WIDTH, next))));
    } else {
      const maxHeight = Math.max(
        STAGE_MIN_HEIGHT, window.innerHeight - STAGE_MAX_MARGIN);
      const next = drag.startHeight + (event.clientY - drag.startY);
      setStageHeight(Math.round(
        Math.min(maxHeight, Math.max(STAGE_MIN_HEIGHT, next))));
    }
  };

  const endResize = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = resizeRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    resizeRef.current = null;
    setResizeMode(null);
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };

  const resetInspectorWidth = () => {
    setInspectorWidth(INSPECTOR_DEFAULT_WIDTH);
  };

  const resetStageHeight = () => {
    setStageHeight(null);
  };

  const stageStyle = {
    '--inspector-width': `${inspectorWidth}px`,
    '--stage-height': isFullscreen
      ? 'calc(100vh - 1.5rem)'
      : stageHeight === null
        ? 'calc(100vh - 19rem)'
        : `${stageHeight}px`,
  } as CSSProperties;

  const showStudio = hasGraph || canvasView === 'spatial';
  const showInitialLoading = canvasView === 'rdf' && !graph && !error;
  const isEmpty = canvasView === 'rdf' && !!graph && graph.nodes.length === 0;
  const isBusy = isLoading || isCanvasLoading;
  const statAgents = canvasView === 'spatial'
    ? spatialAgents.size
    : graph?.nodes.length ?? 0;
  const statEdges = canvasView === 'spatial'
    ? spatialEdges.length
    : graph?.edges.length ?? 0;
  const statPipelines = canvasView === 'spatial'
    ? spatialPipelines.length
    : pipelines.length;

  return (
    <div id="screen-4-container" className="space-y-4 animate-fadeIn">
      <div className="bg-gradient-to-r from-slate-900 via-slate-900 to-fuchsia-950/30 p-5 rounded-2xl border border-slate-800 flex flex-col lg:flex-row justify-between items-start lg:items-center gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight flex items-center gap-2">
            <Layers className="w-6 h-6 text-fuchsia-400" />
            Agentic Workflow Studio
          </h1>
          <p className="text-slate-400 text-sm mt-1 max-w-3xl">
            Your Obsidian vault is the pipeline recipe repository. Each
            <code className="mx-1 text-fuchsia-300 bg-slate-950/70 border border-slate-800 rounded px-1 py-0.5 text-[12px] font-mono">agent-workflow-node</code>
            note is an agent; its body is the prompt that agent will receive.
          </p>
        </div>
        <div className="flex flex-wrap items-center justify-end gap-2">
          <button
            id="workflow-deliberation-toggle"
            type="button"
            aria-pressed={deliberationOpen}
            onClick={() => {
              setDeliberationMounted(true);
              setDeliberationOpen(open => !open);
            }}
            title="Open the multi-agent deliberation monitor"
            className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-[11px] font-semibold transition-colors cursor-pointer ${
              deliberationOpen
                ? 'border-fuchsia-500/60 bg-fuchsia-600 text-white shadow-sm shadow-fuchsia-950/40'
                : 'border-slate-700 bg-slate-950 text-slate-300 hover:bg-slate-800 hover:text-white'
            }`}
          >
            <FlaskConical className="w-3.5 h-3.5" />
            <span>Deliberation</span>
          </button>
          <div
            id="workflow-view-switcher"
            role="group"
            aria-label="Workflow view mode"
            className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950 p-1"
          >
            <button
              type="button"
              id="workflow-view-rdf"
              aria-pressed={canvasView === 'rdf'}
              onClick={() => switchCanvasView('rdf')}
              title="Force-directed RDF topology from agent notes and outputs links"
              className={`flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-[11px] font-semibold transition-colors cursor-pointer ${
                canvasView === 'rdf'
                  ? 'bg-fuchsia-600 text-white shadow-sm shadow-fuchsia-950/40'
                  : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
              }`}
            >
              <Network className="w-3.5 h-3.5" />
              <span>RDF Topology</span>
            </button>
            <button
              type="button"
              id="workflow-view-spatial"
              aria-pressed={canvasView === 'spatial'}
              onClick={() => switchCanvasView('spatial')}
              title="Native Obsidian .canvas layout with authored x/y positions"
              className={`flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-[11px] font-semibold transition-colors cursor-pointer ${
                canvasView === 'spatial'
                  ? 'bg-fuchsia-600 text-white shadow-sm shadow-fuchsia-950/40'
                  : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
              }`}
            >
              <LayoutGrid className="w-3.5 h-3.5" />
              <span>Obsidian Canvas</span>
            </button>
          </div>
          <div className="px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-right">
            <span className="block text-[10px] uppercase tracking-wider text-slate-500 font-mono">Project</span>
            <span className="block text-xs font-semibold text-slate-200">{project || '—'}</span>
          </div>
          <button
            type="button"
            id="workflow-fullscreen"
            onClick={() => setIsFullscreen(previous => !previous)}
            disabled={!canFullscreen}
            aria-pressed={isFullscreen}
            title={isFullscreen
              ? 'Leave full screen (Esc)'
              : 'Fill the viewport with the canvas stage'}
            className="flex items-center justify-center rounded-lg border border-slate-700 bg-slate-900 p-2.5 text-slate-300 transition-colors hover:border-fuchsia-500/50 hover:text-white disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer"
          >
            {isFullscreen
              ? <Minimize2 className="w-4 h-4" />
              : <Maximize2 className="w-4 h-4" />}
          </button>
          <button
            type="button"
            onClick={() => {
              void load();
              void loadSpatialCanvas(canvasPath);
              setPrivateRefreshSeq(seq => seq + 1);
            }}
            disabled={isBusy}
            title="Re-read the project's Verse/02.research_vault folder and canvases"
            className="flex items-center gap-2 bg-fuchsia-600 hover:bg-fuchsia-500 disabled:opacity-60 active:scale-95 text-white text-xs font-semibold px-3.5 py-2.5 rounded-lg shadow-lg shadow-fuchsia-600/20 transition-all cursor-pointer"
          >
            <RefreshCw className={`w-4 h-4 ${isBusy ? 'animate-spin' : ''}`} />
            <span>{isBusy ? 'Reading…' : 'Reload vault'}</span>
          </button>
        </div>
      </div>

      {showInitialLoading && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-12 flex flex-col items-center gap-3">
          <RefreshCw className="w-6 h-6 text-fuchsia-400 animate-spin" />
          <p className="text-sm text-slate-400">Reading the Obsidian vault…</p>
        </div>
      )}

      {error && !graph && canvasView === 'rdf' && (
        <div className="bg-slate-900 border border-amber-500/40 rounded-xl p-6 space-y-4">
          <div className="flex items-center gap-2 text-amber-300">
            <AlertCircle className="w-5 h-5" />
            <h2 className="text-base font-semibold">Vault unavailable</h2>
          </div>
          <p className="text-sm text-slate-300">{error}</p>
          <div className="rounded-lg bg-slate-950 border border-slate-800 p-3">
            <p className="text-[11px] uppercase tracking-wider text-slate-500 font-mono">Expected location</p>
            <code className="text-xs text-slate-300 font-mono break-all">
              {project}/Verse/02.research_vault/
            </code>
          </div>
          <NoteTemplate onCopy={copyTemplate} copied={copied} />
        </div>
      )}

      {isEmpty && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-4">
          <div className="flex items-center gap-2 text-slate-200">
            <FolderTree className="w-5 h-5 text-fuchsia-400" />
            <h2 className="text-base font-semibold">The vault is ready</h2>
          </div>
          <p className="text-sm text-slate-400">
            No notes are typed <code className="text-fuchsia-300 font-mono">agent-workflow-node</code> yet.
            Add one Markdown note per agent; the next reload will draw the pipeline.
          </p>
          <NoteTemplate onCopy={copyTemplate} copied={copied} />
        </div>
      )}

      {showStudio && (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <Stat icon={User} label="Agents" value={statAgents} />
            <Stat icon={ArrowRight} label="Data-flow edges" value={statEdges} />
            <Stat icon={Layers} label="Pipelines" value={statPipelines} />
            <Stat
              icon={canvasView === 'spatial' ? LayoutGrid : FolderTree}
              label={canvasView === 'spatial' ? 'Canvas nodes' : 'Vault'}
              value={canvasView === 'spatial'
                ? spatialNodes.length
                : 'Verse/02.research_vault'}
            />
          </div>

          {deliberationMounted && (
            <div id="deliberation-panel" hidden={!deliberationOpen}>
              <DeliberationMonitor
                user={user}
                project={project}
                onLog={onLog}
                onRunStarted={(canvasPath, runId) => onLog?.(
                  `Deliberation run ${runId} started; canvas ${canvasPath}`)}
              />
            </div>
          )}

          {canvasView === 'rdf' && error && (
            <div className="bg-amber-500/10 border border-amber-500/40 rounded-lg px-3 py-2 text-xs text-amber-200 flex items-center gap-2">
              <AlertCircle className="w-3.5 h-3.5 shrink-0" />
              <span>{error} Showing the last successful load.</span>
            </div>
          )}

          {canvasView === 'rdf' ? (
            graph && graph.nodes.length > 0 && (
              <div className="flex flex-col gap-1.5">
                <div
                  ref={stageRef}
                  id="workflow-stage"
                  style={stageStyle}
                  className={`flex flex-col xl:flex-row xl:items-stretch gap-3 ${
                    isFullscreen
                      ? 'fixed inset-0 z-[90] h-screen w-screen overflow-auto bg-slate-950 p-3'
                      : ''
                  }`}
                >
              <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden flex flex-col min-h-[560px] xl:min-h-0 xl:flex-1 xl:min-w-0 xl:h-[var(--stage-height)]">
                <div className="px-4 py-2.5 border-b border-slate-800 flex items-center justify-between gap-3">
                  <span className="text-xs font-semibold text-slate-200 flex items-center gap-2">
                    <Activity className="w-3.5 h-3.5 text-fuchsia-400" />
                    Pipeline canvas
                  </span>
                  <div className="flex items-center gap-2">
                    <span className="text-[10px] font-mono text-slate-500">
                      {graph.nodes.length} agents · {graph.edges.length} links
                    </span>
                    {isFullscreen && (
                      <button
                        type="button"
                        id="workflow-fullscreen-exit"
                        onClick={() => setIsFullscreen(false)}
                        title="Leave full screen (Esc)"
                        aria-label="Leave full screen"
                        className="flex h-6 items-center gap-1 rounded-md border border-slate-700 bg-slate-800 px-2 text-[10px] font-medium text-slate-300 transition-colors hover:bg-slate-700 hover:text-white cursor-pointer"
                      >
                        <Minimize2 className="h-3 w-3" />
                        <span>Exit</span>
                      </button>
                    )}
                  </div>
                </div>
                <div className="flex-1 min-h-0">
                  <iframe
                    ref={iframeRef}
                    id="workflow-vis-iframe"
                    title="Agentic workflow graph"
                    srcDoc={graphHtml}
                    className="w-full h-full border-none bg-slate-950"
                    sandbox="allow-scripts allow-modals"
                  />
                </div>
              </div>

              {/* Canvas ↔ inspector splitter. Hidden while the studio is
                  stacked on narrow screens, where the panes already span the
                  full width, and while the chat is a rail with nothing to
                  resize. */}
              {!isChatMinimized && (
              <div
                role="separator"
                aria-orientation="vertical"
                aria-label="Resize the pipeline canvas and the agent inspector"
                id="workflow-inspector-resizer"
                title="Drag left/right to resize the canvas and inspector (double-click to reset)"
                onPointerDown={event => beginResize('width', event)}
                onPointerMove={moveResize}
                onPointerUp={endResize}
                onPointerCancel={endResize}
                onDoubleClick={resetInspectorWidth}
                className={`hidden xl:flex w-2 items-center justify-center shrink-0 cursor-col-resize select-none z-20 group rounded transition-colors ${
                  resizeMode === 'width' ? 'bg-fuchsia-600/20' : 'hover:bg-fuchsia-900/20'
                }`}
              >
                <div className={`w-1.5 rounded-full transition-all flex flex-col items-center justify-center ${
                  resizeMode === 'width'
                    ? 'bg-fuchsia-400 h-24 shadow-lg shadow-fuchsia-500/50'
                    : 'bg-slate-700/80 group-hover:bg-fuchsia-400 h-14 group-hover:h-20'
                }`}>
                  <GripVertical className="w-2.5 h-2.5 text-slate-950" />
                </div>
              </div>
              )}

              <WorkflowAgentInspector
                selected={selected}
                user={user}
                project={project}
                view={view}
                messages={selected ? chats[selected.id] ?? [] : []}
                onMessages={updater => {
                  if (!selected) return;
                  setChats(previous => ({
                    ...previous,
                    [selected.id]: updater(previous[selected.id] ?? []),
                  }));
                }}
                onViewChange={setView}
                onSavePrompt={selected
                  ? prompt => saveAgentPrompt(selected.id, prompt)
                  : undefined}
                onLog={onLog}
                isMinimized={isChatMinimized}
                onToggleMinimize={() =>
                  setIsChatMinimized(previous => !previous)}
                className="w-full min-h-[420px] xl:min-h-0 xl:h-[var(--stage-height)] xl:w-[var(--inspector-width)] xl:shrink-0"
              />
            </div>

            {/* Both panes share a height; this grip resizes them together. */}
            {!isFullscreen && (
            <div
              role="separator"
              aria-orientation="horizontal"
              aria-label="Resize the workflow studio panes vertically"
              id="workflow-stage-resizer"
              title="Drag up/down to resize both studio panes (double-click to reset)"
              onPointerDown={event => beginResize('height', event)}
              onPointerMove={moveResize}
              onPointerUp={endResize}
              onPointerCancel={endResize}
              onDoubleClick={resetStageHeight}
              className={`hidden xl:flex h-3 items-center justify-center cursor-row-resize select-none group rounded transition-colors ${
                resizeMode === 'height' ? 'bg-fuchsia-600/20' : 'hover:bg-fuchsia-900/20'
              }`}
            >
              <div className={`h-1.5 rounded-full transition-all flex items-center justify-center px-4 ${
                resizeMode === 'height'
                  ? 'bg-fuchsia-400 w-36 shadow-lg shadow-fuchsia-500/50'
                  : 'bg-slate-700/80 group-hover:bg-fuchsia-400 w-24 group-hover:w-32'
              }`}>
                <GripHorizontal className="w-3 h-3 text-slate-950" />
              </div>
            </div>
            )}
              </div>
            )
          ) : (
            <div className="flex flex-col gap-2">
              <AgentWorkspaceTabs
                agents={Array.from(spatialAgents.values())}
                activeId={workspaceAgentId}
                openIds={openWorkspaces}
                onSelect={selectAgentWorkspace}
              >
                <SpatialBroadcastControls
                  canRecord={openWorkspaces.length > 0}
                  onBroadcast={broadcastToOpenWorkspaces}
                  onLog={onLog}
                />
              </AgentWorkspaceTabs>

              <div
                id="workflow-spatial-stage"
                style={stageStyle}
                className={`bg-slate-900 border border-slate-800 rounded-xl overflow-hidden flex flex-col ${
                  isFullscreen
                    ? 'fixed inset-0 z-[90] h-screen w-screen p-3'
                    : 'min-h-[560px] xl:min-h-0 xl:h-[var(--stage-height)]'
                }`}
              >
                {workspaceAgentId ? (
                  <div className="flex min-h-0 flex-1 flex-col">
                    {openWorkspaces.map(agentId => {
                      const agent = spatialAgents.get(agentId);
                      if (!agent) return null;
                      return (
                        <AgentWorkspace
                          key={agentId}
                          user={user}
                          project={project}
                          agent={agent}
                          active={agentId === workspaceAgentId}
                          messages={chats[agentId] ?? []}
                          onMessages={updater => setChats(previous => ({
                            ...previous,
                            [agentId]: updater(previous[agentId] ?? []),
                          }))}
                          broadcast={broadcast}
                          domSuffix={domSafe(agentId)}
                          privateRefreshSeq={privateRefreshSeq}
                          isFullscreen={isFullscreen}
                          onExitFullscreen={() => setIsFullscreen(false)}
                          onSavedPrompt={applyAgentNote}
                          onLog={onLog}
                        />
                      );
                    })}
                  </div>
                ) : (
                  <>
                <div className="px-4 py-2.5 border-b border-slate-800 flex flex-wrap items-center justify-between gap-3">
                  <span className="text-xs font-semibold text-slate-200 flex items-center gap-2">
                    <LayoutGrid className="w-3.5 h-3.5 text-fuchsia-400" />
                    Obsidian spatial canvas
                  </span>
                  <div className="flex flex-wrap items-center gap-2">
                    {canvases.length > 1 ? (
                      <select
                        id="spatial-canvas-selector"
                        value={canvasPath}
                        onChange={event => chooseCanvas(event.target.value)}
                        aria-label="Obsidian canvas layout"
                        className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] font-mono text-slate-300 focus:border-fuchsia-500/60 focus:outline-none"
                      >
                        {canvases.map(entry => (
                          <option key={entry.path} value={entry.path}>
                            {entry.name}{entry.error ? ' (invalid)' : ''}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <span
                        id="spatial-canvas-name"
                        className="text-[10px] font-mono text-slate-400"
                      >
                        {spatialCanvas?.canvas_name
                          || canvases[0]?.name
                          || 'No canvas'}
                      </span>
                    )}
                    <span
                      id="spatial-node-count"
                      className="text-[10px] font-mono text-slate-500"
                    >
                      {spatialNodes.length} nodes · {spatialEdges.length}{' '}
                      {spatialEdges.length === 1 ? 'edge' : 'edges'}
                    </span>
                    <button
                      type="button"
                      id="experiment-open"
                      onClick={() => setExperimentOpen(true)}
                      title="Run the selected scenario's cast along its canvas pass chain"
                      className="flex items-center gap-1 rounded-md border border-amber-500/40 bg-amber-500/10 px-2 py-1.5 text-[10px] font-semibold text-amber-200 transition-colors hover:bg-amber-500/20 cursor-pointer"
                    >
                      <FlaskConical className="h-3 w-3" />
                      <span>Initiate deliberation experiment</span>
                    </button>
                    <button
                      type="button"
                      id="spatial-select-toggle"
                      onClick={() => setSpatialSelectionMode(previous => !previous)}
                      aria-pressed={spatialSelectionMode}
                      title={spatialSelectionMode
                        ? 'Stop drag-select; clicks still select one card'
                        : 'Arm drag-select: drag empty canvas to select several cards'}
                      className={`flex items-center gap-1 rounded-md border px-2 py-1.5 text-[10px] font-semibold transition-colors cursor-pointer ${
                        spatialSelectionMode
                          ? 'border-fuchsia-500/60 bg-fuchsia-500/20 text-fuchsia-200'
                          : 'border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700'
                      }`}
                    >
                      <MousePointer2 className="h-3 w-3" />
                      <span>Select</span>
                    </button>
                    <button
                      type="button"
                      id="spatial-inspector-toggle"
                      onClick={() => setSpatialInspectorOpen(previous => !previous)}
                      aria-pressed={spatialInspectorOpen}
                      title={spatialInspectorOpen
                        ? 'Hide the selected agent dashboard'
                        : 'Show the selected agent dashboard'}
                      className={`flex items-center gap-1 rounded-md border px-2 py-1.5 text-[10px] font-semibold transition-colors cursor-pointer ${
                        spatialInspectorOpen
                          ? 'border-sky-500/60 bg-sky-500/20 text-sky-200'
                          : 'border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700'
                      }`}
                    >
                      <PanelRight className="h-3 w-3" />
                      <span>Inspector</span>
                    </button>
                    {spatialSelected.length > 0 && (
                      <span
                        id="spatial-selection-count"
                        data-selection-count={spatialSelected.length}
                        className="rounded-full border border-fuchsia-500/30 bg-fuchsia-500/10 px-1.5 py-0.5 text-[9px] font-mono text-fuchsia-300"
                      >
                        {spatialSelected.length} selected
                      </span>
                    )}
                    {spatialSelected.length > 0 && (
                      <button
                        type="button"
                        id="spatial-selection-clear"
                        onClick={clearSpatialSelection}
                        title="Clear the selection"
                        aria-label="Clear the selection"
                        className="flex h-6 w-6 items-center justify-center rounded-md border border-slate-700 bg-slate-800 text-slate-400 transition-colors hover:bg-slate-700 hover:text-white cursor-pointer"
                      >
                        <X className="h-3 w-3" />
                      </button>
                    )}
                    <button
                      type="button"
                      id="spatial-reset-layout"
                      onClick={resetSpatialLayout}
                      disabled={!spatialCanvas || !hasCanvasMoves}
                      title="Restore the positions authored in the .canvas file"
                      className="flex items-center justify-center rounded-md border border-slate-700 bg-slate-800 p-1.5 text-slate-300 hover:bg-slate-700 disabled:opacity-50 transition-colors cursor-pointer disabled:cursor-not-allowed"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      id="spatial-reload"
                      onClick={() => { void loadSpatialCanvas(canvasPath); }}
                      disabled={isCanvasLoading}
                      title="Re-read the selected .canvas file"
                      className="flex items-center justify-center rounded-md border border-slate-700 bg-slate-800 p-1.5 text-slate-300 hover:bg-slate-700 disabled:opacity-50 transition-colors cursor-pointer"
                    >
                      <RefreshCw className={`h-3.5 w-3.5 ${isCanvasLoading ? 'animate-spin' : ''}`} />
                    </button>
                    {isFullscreen && (
                      <button
                        type="button"
                        id="spatial-fullscreen-exit"
                        onClick={() => setIsFullscreen(false)}
                        title="Leave full screen (Esc)"
                        aria-label="Leave full screen"
                        className="flex h-7 items-center gap-1 rounded-md border border-slate-700 bg-slate-800 px-2 text-[10px] font-medium text-slate-300 transition-colors hover:bg-slate-700 hover:text-white cursor-pointer"
                      >
                        <Minimize2 className="h-3 w-3" />
                        <span>Exit</span>
                      </button>
                    )}
                  </div>
                </div>
                <div className="flex-1 min-h-0 flex flex-col">
                  {canvasError && (
                    <div
                      id="spatial-error"
                      className="m-3 flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200"
                    >
                      <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                      <span>{canvasError}</span>
                    </div>
                  )}
                  <div className="flex-1 min-h-0 flex flex-col overflow-y-auto xl:flex-row xl:overflow-hidden">
                    <div className="flex-1 min-w-0 min-h-[360px] xl:min-h-0 flex flex-col">
                      {spatialCanvas ? (
                        <div className="relative h-[360px] xl:h-auto flex-1 min-h-0">
                          <CanvasSpatialView
                            canvas={spatialCanvas}
                            positions={activeCanvasPositions}
                            openChatIds={Array.from(new Set([
                              ...openWorkspaces, ...expandedCells,
                            ]))}
                            expandedChatIds={expandedCells}
                            onCloseChat={closeInlineCell}
                            renderChatCell={node => {
                              const agent = canvasAgentFromNode(node);
                              if (!agent) return null;
                              return (
                                <CanvasAgentChatOverlay
                                  embedded
                                  user={user}
                                  project={project}
                                  agent={agent}
                                  messages={chats[agent.id] ?? []}
                                  onMessages={updater => setChats(
                                    previous => ({
                                      ...previous,
                                      [agent.id]: updater(
                                        previous[agent.id] ?? []),
                                    }))}
                                  domPrefix={
                                    `spatial-inline-chat-${domSafe(agent.id)}`}
                                  visible={expandedCells.includes(agent.id)}
                                  onLog={onLog}
                                />
                              );
                            }}
                            onMoveNodes={moveSpatialNodes}
                            onInterrogate={toggleInlineCell}
                            onOpenAgent={openAgentWorkspace}
                            selectionMode={spatialSelectionMode}
                            selectedIds={spatialSelected}
                            onSelectionChange={setSpatialSelected}
                            onFocusNode={focusSpatialNode}
                          />
                        </div>
                      ) : isCanvasLoading ? (
                        <div
                          id="spatial-loading"
                          className="flex flex-1 flex-col items-center justify-center gap-2"
                        >
                          <RefreshCw className="h-5 w-5 animate-spin text-fuchsia-400" />
                          <p className="text-xs text-slate-400">Reading the Obsidian canvas…</p>
                        </div>
                      ) : !canvasError ? (
                        <div
                          id="spatial-empty"
                          className="flex flex-1 flex-col items-center justify-center gap-2 px-6 text-center"
                        >
                          <LayoutGrid className="h-7 w-7 text-slate-700" />
                          <p className="text-sm text-slate-400">No Obsidian canvas layouts yet.</p>
                          <p className="max-w-[360px] text-xs text-slate-600">
                            Save a <code className="font-mono text-fuchsia-300">.canvas</code> file under{' '}
                            <code className="font-mono text-slate-400">Verse/02.research_vault</code>{' '}
                            — Obsidian writes one when you save a canvas — then reload the vault.
                          </p>
                        </div>
                      ) : null}
                    </div>

                    {spatialInspectorOpen && (
                      <WorkflowAgentInspector
                        id="spatial-inspector"
                        selected={spatialFocusedAgent}
                        user={user}
                        project={project}
                        view="prompt"
                        messages={spatialFocusedAgent
                          ? chats[spatialFocusedAgent.id] ?? []
                          : []}
                        onMessages={updater => {
                          if (!spatialFocusedAgent) return;
                          setChats(previous => ({
                            ...previous,
                            [spatialFocusedAgent.id]: updater(
                              previous[spatialFocusedAgent.id] ?? []),
                          }));
                        }}
                        onViewChange={next => {
                          // The integrated workspace is the one chat surface
                          // per agent; the inspector's chat action opens that
                          // persona's tab instead of hosting a second composer
                          // over the transcript.
                          if (next === 'chat') {
                            if (spatialFocusedNode) {
                              openAgentWorkspace(spatialFocusedNode);
                            }
                            return;
                          }
                          setView(next);
                        }}
                        onSavePrompt={spatialFocusedAgent
                          ? prompt => saveAgentPrompt(
                              spatialFocusedAgent.id, prompt)
                          : undefined}
                        onLog={onLog}
                        emptyTitle={spatialFocusedNode
                          ? 'No persona behind this card'
                          : 'Select a card to inspect it'}
                        emptyBody={spatialFocusedNode
                          ? 'Only notes typed agent-workflow-node have a system prompt to chat with.'
                          : 'Click a card, or arm Select and drag a marquee across several cards.'}
                        className="w-auto xl:w-[360px] shrink-0 h-[420px] xl:h-auto xl:min-h-0 m-2 xl:ml-2"
                      >
                        <div className="mb-3 border-b border-slate-800 pb-2">
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-[10px] font-mono uppercase tracking-wider text-slate-500">
                              Selection
                            </span>
                            <span className="text-[10px] font-mono text-slate-500">
                              {spatialSelectedNodes.length}
                            </span>
                          </div>
                          {spatialSelectedNodes.length > 0 ? (
                            <div className="mt-1.5 flex flex-wrap gap-1">
                              {spatialSelectedNodes.map(node => (
                                <button
                                  key={node.id}
                                  type="button"
                                  data-selected-node-id={node.id}
                                  onClick={() => focusSpatialNode(node)}
                                  title={node.label || node.id}
                                  className={`max-w-full truncate rounded-full border px-2 py-0.5 text-[9px] font-mono transition-colors cursor-pointer ${
                                    spatialFocusedId === node.id
                                      ? 'border-fuchsia-500/50 bg-fuchsia-500/15 text-fuchsia-200'
                                      : 'border-slate-700 bg-slate-800/70 text-slate-400 hover:text-slate-200'
                                  }`}
                                >
                                  {node.label || node.id}
                                </button>
                              ))}
                            </div>
                          ) : (
                            <p className="mt-1.5 text-[10px] text-slate-600">
                              No cards selected.
                            </p>
                          )}
                          {spatialFocusedNode && !spatialFocusedAgent && (
                            <div className="mt-2 rounded-md border border-slate-800 bg-slate-950/60 p-2">
                              <div className="truncate text-[10px] text-slate-300">
                                {spatialFocusedNode.label || spatialFocusedNode.id}
                              </div>
                              <code className="mt-0.5 block truncate text-[9px] font-mono text-slate-600">
                                {spatialFocusedNode.note_path
                                  || spatialFocusedNode.file
                                  || spatialFocusedNode.type}
                              </code>
                              <p className="mt-1 text-[10px] text-amber-300/80">
                                This card is not a workflow agent.
                              </p>
                            </div>
                          )}
                        </div>
                      </WorkflowAgentInspector>
                    )}
                  </div>
                </div>
                </>
                )}
              </div>
            </div>
          )}
        </>
      )}
      {canvasView === 'spatial' && (
        <ExperimentConsole
          open={experimentOpen}
          user={user}
          project={project}
          onClose={() => setExperimentOpen(false)}
          onLog={onLog}
        />
      )}
    </div>
  );
}
