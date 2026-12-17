import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { CSSProperties, PointerEvent as ReactPointerEvent } from 'react';
import {
  Activity,
  AlertCircle,
  ArrowRight,
  Check,
  Copy,
  FileText,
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
  Play,
  RefreshCw,
  RotateCcw,
  Save,
  User,
  X,
  type LucideIcon,
} from 'lucide-react';

import {
  api,
  type AgentUiAction,
  type CanvasChatMessage,
  type ExperimentNetworkGraphMeta,
  type ExperimentNetworkSummary,
  type NetworkDiffusionFinal,
  type ObsidianCanvasEdge,
  type ObsidianCanvasNode,
  type ObsidianCanvasResponse,
  type ObsidianCanvasSummary,
  type PersonaFolderSummary,
  type StudioHandoff,
  type TopologyDemoSummary,
} from '../api';
import WorkflowAgentInspector from './WorkflowAgentInspector';
import AgentWorkspace from './AgentWorkspace';
import ExperimentConsole, {
  type ConsoleTab,
} from './ExperimentConsole';
import type { DiffusionLaunch } from './DeliberationMonitor';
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
  /** A navigation request from the global agent; seq makes repeated opens
   *  of the same view observable. */
  agentAction?: { seq: number; action: AgentUiAction } | null;
  /** Structured speech/agent selection handed over from the retrieval lab. */
  studioHandoff?: StudioHandoff | null;
  /** Publish the Studio's active canvas/schema to the global agent context. */
  onExperimentContextChange?: (context: {
    active_schema?: string;
    active_canvas?: string;
  }) => void;
}

/** Posted by the Talos Vis.js iframe when a node is clicked; the studio uses
 *  it to focus the inspector on that agent. */
const WORKFLOW_NODE_MESSAGE = 'TALOS_WORKFLOW_NODE_SELECTED';

/** The small-world experiment's control persona. Unlike the other nodes in a
 *  network run, the spy is a real vault persona whose prompt can be edited. */
const SPY_AGENT_ID = 'the_spy';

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
const EMPTY_CANVAS_EDGES: ObsidianCanvasEdge[] = [];
const EMPTY_EDGE_KEYS: string[] = [];

/** A connection is defined by its endpoints; sides and labels may change. */
function canvasEdgeKey(edge: ObsidianCanvasEdge): string {
  return `${edge.fromNode}\u0000${edge.toNode}`;
}

/** A readable default when promoting a temporary schema. */
function defaultSchemaName(canvasPath: string): string {
  const file = canvasPath.split('/').pop() || 'schema';
  const stem = file.replace(/\.canvas$/i, '').replace(/^draft-/, '');
  return `${stem || 'schema'}-schema`;
}

/** A schema name carried by a saved schema path. */
function schemaNameFromPath(path: string): string {
  return (path.split('/').pop() || '').replace(/\.canvas$/i, '');
}

/** Generated run artifacts are read-only outputs: drawing on one must not
 *  publish a new schema into the experiment picker. */
function isGeneratedArtifactCanvas(path: string): boolean {
  return /^EXPERIMENTS\/(?:Networks|Overviews|\.trash)\//.test(path);
}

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

function metricText(value: unknown): string {
  return value === null || value === undefined || value === ''
    ? '—'
    : String(value);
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

function PersonaFolderPicker({
  folders,
  value,
  defaultValue,
  onChange,
  id,
  compact = false,
}: {
  folders: PersonaFolderSummary[];
  value: string;
  defaultValue: string;
  onChange: (folder: string) => void;
  id: string;
  compact?: boolean;
}) {
  const customValue = '__custom_folder__';
  const selected = value || defaultValue;
  const [customOpen, setCustomOpen] = useState(false);
  const [customPath, setCustomPath] = useState(value || '');
  const [customError, setCustomError] = useState('');

  const applyCustom = () => {
    const cleaned = customPath.trim().replace(/\\/g, '/');
    if (!cleaned) {
      setCustomError('Enter a project-relative folder.');
      return;
    }
    setCustomError('');
    setCustomOpen(false);
    onChange(cleaned);
  };

  return (
    <div className="flex flex-wrap items-center gap-1.5">
      <label
        className={`flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950 ${
          compact ? 'px-2 py-1' : 'px-2 py-1.5'
        }`}
      >
        <FolderTree className={`${compact ? 'h-3 w-3' : 'h-3.5 w-3.5'} text-fuchsia-400`} />
        <span className="text-[9px] uppercase tracking-wider text-slate-500 font-mono">
          Personas
        </span>
        <select
          id={id}
          value={customOpen ? customValue : selected}
          onChange={event => {
            if (event.target.value === customValue) {
              setCustomPath(value || '');
              setCustomError('');
              setCustomOpen(true);
            } else {
              setCustomOpen(false);
              setCustomError('');
              onChange(event.target.value);
            }
          }}
          title="Choose the folder containing persona notes"
          aria-label="Persona folder"
          className="max-w-[260px] rounded border border-slate-700 bg-slate-900 px-1.5 py-1 text-[10px] text-slate-200"
        >
          {folders.length === 0 && (
            <option value={selected}>{selected}</option>
          )}
          {folders.map(item => (
            <option key={item.folder} value={item.folder}>
              {item.folder} · {item.persona_count}{' '}
              persona{item.persona_count === 1 ? '' : 's'}
            </option>
          ))}
          {value
            && !folders.some(item => item.folder === value)
            && (
              <option value={value}>{value}</option>
            )}
          <option value={customValue}>Custom folder…</option>
        </select>
      </label>
      {customOpen && (
        <div className="flex items-center gap-1 rounded-lg border border-fuchsia-500/40 bg-slate-950 px-1.5 py-1">
          <input
            id={`${id}-custom`}
            type="text"
            value={customPath}
            onChange={event => setCustomPath(event.target.value)}
            onKeyDown={event => {
              if (event.key === 'Enter') {
                event.preventDefault();
                applyCustom();
              } else if (event.key === 'Escape') {
                setCustomOpen(false);
                setCustomError('');
              }
            }}
            placeholder="relative/folder"
            aria-label="Custom persona folder (project-relative)"
            className="w-40 rounded border border-slate-700 bg-slate-900 px-1.5 py-1 text-[10px] text-slate-200 placeholder:text-slate-600"
          />
          <button
            type="button"
            id={`${id}-apply`}
            onClick={applyCustom}
            className="rounded border border-fuchsia-500/50 bg-fuchsia-600/20 px-1.5 py-1 text-[10px] font-semibold text-fuchsia-200 hover:bg-fuchsia-600/35 cursor-pointer"
          >
            Use
          </button>
          <button
            type="button"
            onClick={() => {
              setCustomOpen(false);
              setCustomError('');
            }}
            aria-label="Cancel custom folder"
            title="Cancel custom folder"
            className="px-1 text-[12px] text-slate-400 hover:text-white cursor-pointer"
          >
            ×
          </button>
        </div>
      )}
      {customError && (
        <span className="text-[10px] text-amber-300">{customError}</span>
      )}
    </div>
  );
}

export default function WorkflowStudio({
  user,
  project,
  onLog,
  agentAction,
  studioHandoff,
  onExperimentContextChange,
}: WorkflowStudioProps) {
  const [graph, setGraph] = useState<LoadedGraph | null>(null);
  const [selected, setSelected] = useState<GraphNodeData | null>(null);
  // Network graph nodes carry a compact run summary as systemPrompt; the spy
  // is the exception, so its real note body is fetched for the chat editor.
  const [networkSpyPrompt, setNetworkSpyPrompt] =
    useState<string | null>(null);
  const [view, setView] = useState<'prompt' | 'chat'>('prompt');
  // The agent chat collapses to a rail; the canvas takes back its width.
  const [isChatMinimized, setIsChatMinimized] = useState<boolean>(false);
  const [chats, setChats] = useState<Record<string, CanvasChatMessage[]>>({});
  const [canvasView, setCanvasView] = useState<CanvasViewMode>('rdf');
  const [experimentOpen, setExperimentOpen] = useState(false);
  const [networkExperiments, setNetworkExperiments] =
    useState<ExperimentNetworkSummary[]>([]);
  const [topologyDemos, setTopologyDemos] =
    useState<TopologyDemoSummary[]>([]);
  const [networkExperimentId, setNetworkExperimentId] = useState('');
  const [selectedTopology, setSelectedTopology] = useState('');
  const [networkGraphMeta, setNetworkGraphMeta] =
    useState<ExperimentNetworkGraphMeta | null>(null);
  const [diffusionRunning, setDiffusionRunning] = useState(false);
  const [diffusionLaunch, setDiffusionLaunch] =
    useState<DiffusionLaunch | null>(null);
  const diffusionSeqRef = useRef(0);
  const [diffusionNotice, setDiffusionNotice] = useState<string | null>(null);
  const [diffusionError, setDiffusionError] = useState<string | null>(null);
  const [experimentTabRequest, setExperimentTabRequest] =
    useState<ConsoleTab | null>(null);
  // Increments on every request so asking for the tab already in view still
  // re-applies it after the user has clicked elsewhere.
  const [experimentTabRequestSeq, setExperimentTabRequestSeq] = useState(0);
  useEffect(() => {
    if (!studioHandoff) return;
    setExperimentOpen(true);
    setExperimentTabRequest('setup');
    setExperimentTabRequestSeq(previous => previous + 1);
  }, [studioHandoff?.generated_at]);
  const networkExperimentRef = useRef('');
  const topologyRef = useRef('');
  const personaFolderRef = useRef('');
  const personaFolderRequestRef = useRef(0);
  const [personaFolder, setPersonaFolder] = useState('');
  const [personaFolders, setPersonaFolders] =
    useState<PersonaFolderSummary[]>([]);
  const [defaultPersonaFolder, setDefaultPersonaFolder] =
    useState('Verse/02.research_vault');
  const isNetworkGraph = Boolean(networkExperimentId || selectedTopology);
  const isSpySelected = isNetworkGraph && (
    selected?.id === SPY_AGENT_ID || selected?.pipeline === 'network_control'
  );
  // The experiment console owns every experiment's settings and results.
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
  // Connections drawn in this session. The source .canvas is never rewritten;
  // the backend materializes the merged set as a marked draft schema.
  const [canvasExtraEdges, setCanvasExtraEdges] = useState<
    Record<string, ObsidianCanvasEdge[]>
  >({});
  // Source connections removed in this session. Like a drawn edge, a removal
  // only changes the working schema; the authored .canvas is never rewritten.
  const [canvasEdgeRemovals, setCanvasEdgeRemovals] = useState<
    Record<string, string[]>
  >({});
  const [draftSchemaPath, setDraftSchemaPath] = useState<
    Record<string, string>
  >({});
  const [savedSchemaPath, setSavedSchemaPath] = useState<
    Record<string, string>
  >({});
  const [schemaSaveOpen, setSchemaSaveOpen] = useState<boolean>(false);
  const [schemaSaveName, setSchemaSaveName] = useState<string>('');
  const [schemaSaveBusy, setSchemaSaveBusy] = useState<boolean>(false);
  const [schemaSaveError, setSchemaSaveError] = useState<string | null>(null);

  // The auto-save queue reads the current saved name without making every
  // callback depend on the state value.
  useEffect(() => {
    savedSchemaPathRef.current = savedSchemaPath;
  }, [savedSchemaPath]);

  // The naming form belongs to one canvas; switching canvases discards it.
  useEffect(() => {
    setSchemaSaveOpen(false);
    setSchemaSaveError(null);
  }, [canvasPath]);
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
  // Auto-save is serialized per canvas. Each queued topology gets a sequence
  // number; only the newest state may report success or failure, so rapidly
  // drawing several edges produces one file (the last state) and one notice.
  const autoSaveSeqRef = useRef<Record<string, number>>({});
  const autoSaveChainRef =
    useRef<Record<string, Promise<string | undefined>>>({});
  const savedSchemaPathRef = useRef<Record<string, string>>({});
  const onLogRef = useRef(onLog);

  useEffect(() => {
    onLogRef.current = onLog;
  }, [onLog]);

  // The network graph's spy node carries a run summary, not the editable
  // persona body. Read the real note when the spy is selected so the chat
  // prompt editor starts from what the next run will actually use.
  useEffect(() => {
    if (!isSpySelected) {
      setNetworkSpyPrompt(null);
      return;
    }
    let cancelled = false;
    setNetworkSpyPrompt(null);
    api.getAgentNote(
      user, project, SPY_AGENT_ID, personaFolderRef.current || undefined)
      .then(note => {
        if (cancelled) return;
        if (!note.ok) {
          onLogRef.current?.(
            `Could not read the spy prompt: `
            + `${note.error ?? 'unknown error'}`,
            'warn',
          );
          return;
        }
        setNetworkSpyPrompt(note.system_prompt ?? '');
      })
      .catch((error: unknown) => {
        if (cancelled) return;
        const message = error instanceof Error ? error.message : String(error);
        onLogRef.current?.(`Could not read the spy prompt: ${message}`, 'warn');
      });
    return () => {
      cancelled = true;
    };
  }, [isSpySelected, user, project]);

  /** Discover project folders containing persona notes and choose one. */
  const loadPersonaFolders = useCallback(async (): Promise<string> => {
    if (!user || !project) return '';
    const requestId = ++personaFolderRequestRef.current;
    const fallback = 'Verse/02.research_vault';
    try {
      const response = await api.personaFolders(user, project);
      if (requestId !== personaFolderRequestRef.current) {
        return personaFolderRef.current;
      }
      if (!response.ok) {
        setPersonaFolders([]);
        setDefaultPersonaFolder(fallback);
        personaFolderRef.current = fallback;
        setPersonaFolder(fallback);
        return fallback;
      }
      const folders = response.folders ?? [];
      const defaultFolder = response.default_folder || fallback;
      setPersonaFolders(folders);
      setDefaultPersonaFolder(defaultFolder);
      let stored = '';
      try {
        stored = localStorage.getItem(
          `talos.personaFolder.${user}.${project}`) || '';
      } catch {
        stored = '';
      }
      const available = new Set(folders.map(row => row.folder));
      const defaultEntry = folders.find(row => row.folder === defaultFolder);
      const best = [...folders].sort((left, right) => (
        right.persona_count - left.persona_count
        || left.folder.localeCompare(right.folder)
      ))[0];
      let next = '';
      if (stored && (available.has(stored) || stored !== defaultFolder)) {
        // Keep an explicit custom folder even when discovery did not list it;
        // if it is wrong, the error panel and picker let the user fix it.
        next = stored;
      } else if (defaultEntry && defaultEntry.persona_count > 0) {
        next = defaultEntry.folder;
      } else if (best && best.persona_count > 0) {
        next = best.folder;
      } else if (defaultEntry) {
        next = defaultEntry.folder;
      } else {
        next = best?.folder || defaultFolder;
      }
      personaFolderRef.current = next;
      setPersonaFolder(next);
      return next;
    } catch {
      if (requestId !== personaFolderRequestRef.current) {
        return personaFolderRef.current;
      }
      setPersonaFolders([]);
      setDefaultPersonaFolder(fallback);
      personaFolderRef.current = fallback;
      setPersonaFolder(fallback);
      return fallback;
    }
  }, [user, project]);

  const load = useCallback(async () => {
    if (!user || !project) {
      setError('Choose a user and project before loading the workflow vault.');
      return;
    }
    const experimentId = networkExperimentRef.current;
    const topology = topologyRef.current;
    const requestId = ++requestIdRef.current;
    setIsLoading(true);
    setError(null);
    try {
      const res = await api.workflowGraph(
        user, project,
        experimentId || undefined,
        topology || undefined,
        personaFolderRef.current || undefined);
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
        color: node.color,
      }));
      const edges: GraphEdgeData[] = res.edges.map(edge => ({
        source: edge.from,
        target: edge.to,
        label: edge.label,
        type: edge.label === 'linkedTo'
          ? 'talos:linkedTo'
          : 'talos:passesOutputTo',
        color: edge.color,
      }));
      setGraph({ nodes, edges });
      setNetworkGraphMeta(
        experimentId || topology ? (res.network ?? null) : null);
      setSelected(prev => {
        const keep = prev ? nodes.find(node => node.id === prev.id) : undefined;
        return keep ?? nodes[0] ?? null;
      });
      if (topology) {
        onLogRef.current?.(
          `Topology demo '${topology}' loaded: ${nodes.length} nodes, `
          + `${edges.length} neighbour links.`);
      } else if (experimentId) {
        onLogRef.current?.(
          `Network run '${experimentId}' loaded: ${nodes.length} nodes, `
          + `${edges.length} neighbour links.`);
      } else {
        const agentWord = nodes.length === 1 ? 'agent' : 'agents';
        const edgeWord = edges.length === 1 ? 'edge' : 'edges';
        onLogRef.current?.(
          `Workflow vault loaded: ${nodes.length} ${agentWord}, ${edges.length} data-flow ${edgeWord}.`
        );
      }
    } catch (err) {
      if (requestId !== requestIdRef.current) return;
      const message = err instanceof Error ? err.message : String(err);
      setError(message);
      onLogRef.current?.(
        topology
          ? `Topology demo load failed: ${message}`
          : experimentId
            ? `Network run load failed: ${message}`
            : `Workflow vault load failed: ${message}`,
        'warn');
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
      const list = await api.obsidianCanvases(
        user, project, personaFolderRef.current || undefined);
      if (requestId !== canvasRequestIdRef.current) return;
      if (!list.ok) {
        throw new Error(list.error || 'The canvas folder could not be read.');
      }
      const wanted = (requestedPath || '').trim();
      let entries = list.canvases ?? [];
      // The generic picker hides generated EXPERIMENTS/Networks/*.canvas
      // files, but the experiment console opens one by exact path. Keep that
      // path as a single selector option so the active run still has a label.
      if (wanted && !entries.some(entry => entry.path === wanted)) {
        const file = wanted.split('/').pop() || wanted;
        const parent = wanted.split('/').slice(-2, -1)[0] || '';
        entries = [...entries, {
          name: parent
            ? `${file.replace(/\.canvas$/i, '')} (${parent})`
            : file.replace(/\.canvas$/i, ''),
          path: wanted,
          node_count: 0,
          edge_count: 0,
        }];
      }
      setCanvases(entries);
      // A broken canvas should not become the default just because its path
      // sorts first; only an explicit pick may open it for its error. An
      // authored canvas also wins over a generated draft/schema, so the
      // auto-save artifacts cannot steal the first view.
      const chosen = entries.find(entry => entry.path === wanted)
        ?? entries.find(entry => !entry.error && !entry.draft && !entry.schema)
        ?? entries.find(entry => !entry.error && !entry.draft)
        ?? entries.find(entry => !entry.error)
        ?? entries[0]
        ?? null;
      setCanvasPath(chosen?.path ?? '');
      if (!chosen) {
        onLogRef.current?.('No Obsidian .canvas layouts found in the vault.');
        return;
      }
      // Re-select the schema this canvas already produced, so a reload does
      // not require saving (or naming) it again. The deterministic name is
      // preferred; the marker also survives a manually chosen name.
      const autoPath =
        `EXPERIMENTS/Schemas/${defaultSchemaName(chosen.path)}.canvas`;
      const savedEntry = chosen.schema
        ? chosen
        : entries.find(
          entry => entry.path === autoPath && entry.schema,
        ) ?? entries.find(
          entry => entry.schema && entry.source_canvas === chosen.path,
        );
      setSavedSchemaPath(previous => {
        if (savedEntry) {
          return { ...previous, [chosen.path]: savedEntry.path };
        }
        if (!(chosen.path in previous)) return previous;
        // A schema deleted outside the Studio must not stay selected.
        const next = { ...previous };
        delete next[chosen.path];
        return next;
      });
      const draftEntry = entries.find(
        entry => entry.draft && entry.source === chosen.path,
      );
      setDraftSchemaPath(previous => {
        if (draftEntry) {
          return { ...previous, [chosen.path]: draftEntry.path };
        }
        if (!(chosen.path in previous)) return previous;
        const next = { ...previous };
        delete next[chosen.path];
        return next;
      });
      // The listing already parsed every canvas, so its summary carries the
      // user-facing "Invalid canvas: …" wording. Serve would repeat the raw
      // parser message with an absolute path; prefer the summary.
      if (chosen.error) throw new Error(chosen.error);

      const layout = await api.obsidianCanvas(
        user, project, chosen.path, personaFolderRef.current || undefined);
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

  /** The setup table's source list, kept light: only run summaries, not the
   *  scenarios and the 866-agent cast the experiment console loads. */
  const loadNetworkExperiments = useCallback(async () => {
    if (!user || !project) {
      setNetworkExperiments([]);
      return;
    }
    try {
      const response = await api.listNetworkExperiments(
        user, project, personaFolderRef.current || undefined);
      setNetworkExperiments(response.ok ? response.networks ?? [] : []);
    } catch {
      setNetworkExperiments([]);
    }
  }, [user, project]);

  const loadTopologyDemos = useCallback(async () => {
    if (!user || !project) {
      setTopologyDemos([]);
      return;
    }
    try {
      const response = await api.listTopologyDemos(
        user, project, personaFolderRef.current || undefined);
      setTopologyDemos(response.ok ? response.topologies ?? [] : []);
    } catch {
      setTopologyDemos([]);
    }
  }, [user, project]);

  /** Open the experiment console on a requested tab. */
  const requestExperimentTab = useCallback((tab: ConsoleTab) => {
    setExperimentTabRequest(tab);
    setExperimentTabRequestSeq(seq => seq + 1);
    setExperimentOpen(true);
  }, []);

  /** Switch the RDF view between the vault workflow and one network run. */
  const selectNetworkExperiment = useCallback((experimentId: string) => {
    networkExperimentRef.current = experimentId;
    topologyRef.current = '';
    setSelectedTopology('');
    setNetworkExperimentId(experimentId);
    setNetworkGraphMeta(null);
    setSelected(null);
    setView('prompt');
    setCanvasView('rdf');
    setDiffusionNotice(null);
    setDiffusionError(null);
    void load();
  }, [load]);

  /** Load one topology demo graph without writing a run. */
  const selectTopology = useCallback((topology: string) => {
    networkExperimentRef.current = '';
    topologyRef.current = topology;
    setNetworkExperimentId('');
    setSelectedTopology(topology);
    setNetworkGraphMeta(null);
    setSelected(null);
    setView('prompt');
    setCanvasView('rdf');
    setDiffusionNotice(null);
    setDiffusionError(null);
    void load();
  }, [load]);

  // The agent can ask to open a report/log tab, a network run or a canvas.
  // Screen switching is handled by App; this effect owns Studio-local view.
  useEffect(() => {
    if (!agentAction) return;
    const action = agentAction.action;
    if (action.kind === 'network_experiment') {
      selectNetworkExperiment(action.experiment_id);
      return;
    }
    if (action.kind === 'canvas') {
      setCanvasView('spatial');
      void loadSpatialCanvas(action.path);
      return;
    }
    if (action.kind === 'experiment_tab') {
      requestExperimentTab(action.tab);
    }
  }, [
    agentAction,
    selectNetworkExperiment,
    loadSpatialCanvas,
    requestExperimentTab,
  ]);

  /** Open the multi-agent panel prefilled with the selected graph and start it.
   *
   * The actual provider calls and live Apopsis stream live in the panel; the
   * parent only owns the launch token and the final run selection. */
  const openDiffusion = useCallback(() => {
    const defaults = networkGraphMeta?.defaults;
    if (!defaults || diffusionRunning) return;
    diffusionSeqRef.current += 1;
    setDiffusionLaunch({
      seq: diffusionSeqRef.current,
      defaults,
      scheme: defaults.scheme ?? 'EXPERIMENTS/Schemas/duet_scheme.md',
      maxChars: 600,
      autoStart: true,
    });
    requestExperimentTab('deliberation');
    setCanvasView('rdf');
    setDiffusionRunning(true);
    setDiffusionNotice(null);
    setDiffusionError(null);
  }, [networkGraphMeta, diffusionRunning, requestExperimentTab]);

  /** The live panel's terminal envelope: select the run and report it. */
  const handleDiffusionFinal = useCallback((final: NetworkDiffusionFinal) => {
    setDiffusionRunning(false);
    // A finished launch must not auto-start again if the panel is remounted
    // by a screen switch.
    setDiffusionLaunch(previous => (
      previous ? { ...previous, autoStart: false } : previous));
    if (!final.ok) {
      const message = final.error ?? 'The live diffusion failed.';
      setDiffusionError(message);
      onLogRef.current?.(`Diffusion failed: ${message}`, 'warn');
      return;
    }
    if (final.status === 'stopped') {
      setDiffusionNotice(
        `Diffusion stopped after ${final.turns_completed} reactions.`);
      return;
    }
    const summary = final.summary;
    const experimentId = final.experiment_id ?? final.run_id;
    if (!experimentId) return;
    const coverage = summary?.final_coverage;
    const apopsis = final.apopsis;
    const apopsisCoverage = apopsis
      && typeof apopsis.voted_turns === 'number'
      && typeof apopsis.total_turns === 'number'
      ? ` (${apopsis.voted_turns}/${apopsis.total_turns} voted)`
      : '';
    const apopsisText = apopsis
      ? ` · Apopsis ACC ${
          apopsis.acceptance_mean == null
            ? '—' : apopsis.acceptance_mean.toFixed(2)
        } / QUA ${
          apopsis.quality_mean == null
            ? '—' : apopsis.quality_mean.toFixed(2)
        }${apopsisCoverage}`
      : ' · Apopsis scored';
    void loadNetworkExperiments();
    // Selecting the run clears the banner, so the completion notice is set
    // after the selection to survive the reload.
    selectNetworkExperiment(experimentId);
    setDiffusionNotice(
      `Live diffusion complete · ${summary?.messages ?? final.turns_completed} `
      + `reactions · ${summary?.provider_calls ?? '—'} provider calls · `
      + `${coverage == null ? '—' : `${(coverage * 100).toFixed(1)}%`} `
      + `coverage${apopsisText} · log saved`);
    onLogRef.current?.(
      `Diffusion ${experimentId} complete; log ${final.log_path ?? '—'}`);
  }, [loadNetworkExperiments, selectNetworkExperiment]);

  // The live monitor now lives in the full-screen experiment console; the
  // launch token above is all this parent needs to keep.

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
    networkExperimentRef.current = '';
    topologyRef.current = '';
    setNetworkExperiments([]);
    setTopologyDemos([]);
    setNetworkExperimentId('');
    setSelectedTopology('');
    setNetworkGraphMeta(null);
    setDiffusionRunning(false);
    setDiffusionLaunch(null);
    setDiffusionNotice(null);
    setDiffusionError(null);
    setExperimentTabRequest(null);
    setPersonaFolders([]);
    setPersonaFolder('');
    personaFolderRef.current = '';
    personaFolderRequestRef.current += 1;
    void loadPersonaFolders().then(() => {
      void load();
    });
    void loadSpatialCanvas();
    void loadNetworkExperiments();
    void loadTopologyDemos();
  }, [
    load, loadPersonaFolders, loadSpatialCanvas, loadNetworkExperiments,
    loadTopologyDemos,
  ]);

  const choosePersonaFolder = useCallback((folder: string) => {
    setPersonaFolder(folder);
    personaFolderRef.current = folder;
    try {
      localStorage.setItem(
        `talos.personaFolder.${user}.${project}`, folder);
    } catch {
      /* storage may be unavailable; the selection still applies */
    }
    networkExperimentRef.current = '';
    topologyRef.current = '';
    setNetworkExperimentId('');
    setSelectedTopology('');
    setNetworkGraphMeta(null);
    setGraph(null);
    setSelected(null);
    setView('prompt');
    setChats({});
    setCanvasView('rdf');
    setCanvases([]);
    setCanvasPath('');
    setSpatialCanvas(null);
    setCanvasError(null);
    setSpatialSelectionMode(false);
    setSpatialSelected([]);
    setSpatialFocusedId(null);
    setOpenWorkspaces([]);
    setExpandedCells([]);
    setWorkspaceAgentId(null);
    setDiffusionNotice(null);
    setDiffusionError(null);
    setError(null);
    void load();
    void loadSpatialCanvas();
    void loadNetworkExperiments();
    void loadTopologyDemos();
  }, [load, loadSpatialCanvas, loadNetworkExperiments, loadTopologyDemos,
      project, user]);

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
      graph.nodes, graph.edges, WORKFLOW_NODE_MESSAGE, true,
      networkGraphMeta?.legend);
  }, [graph, networkGraphMeta]);

  const pipelines = useMemo(() => {
    const names = new Set<string>();
    for (const node of graph?.nodes ?? []) names.add(node.pipeline || 'default');
    return Array.from(names).sort();
  }, [graph]);

  const spatialNodes = spatialCanvas?.nodes ?? [];
  const activeCanvasEdges = canvasPath
    ? canvasExtraEdges[canvasPath] ?? EMPTY_CANVAS_EDGES
    : EMPTY_CANVAS_EDGES;
  const activeCanvasEdgeRemovals = canvasPath
    ? canvasEdgeRemovals[canvasPath] ?? EMPTY_EDGE_KEYS
    : EMPTY_EDGE_KEYS;
  const spatialEdges = useMemo(() => {
    const removed = new Set(activeCanvasEdgeRemovals);
    const merged = new Map<string, ObsidianCanvasEdge>();
    // One edge per ordered pair, matching the schema writer. A drawn edge
    // wins over the authored one so a re-drawn connection can change sides.
    for (const edge of spatialCanvas?.edges ?? EMPTY_CANVAS_EDGES) {
      merged.set(canvasEdgeKey(edge), edge);
    }
    for (const edge of activeCanvasEdges) {
      merged.set(canvasEdgeKey(edge), edge);
    }
    return Array.from(merged.values())
      .filter(edge => !removed.has(canvasEdgeKey(edge)));
  }, [spatialCanvas, activeCanvasEdges, activeCanvasEdgeRemovals]);
  const spatialAgentCount = useMemo(() => {
    const agents = new Set<string>();
    for (const node of spatialNodes) {
      if (node.is_agent) agents.add(node.agent_id || node.id);
    }
    return agents.size;
  }, [spatialNodes]);
  const spatialActiveAgentCount = useMemo(() => {
    const agents = new Map<string, string>();
    for (const node of spatialNodes) {
      if (node.is_agent) agents.set(node.id, node.agent_id || node.id);
    }
    const active = new Set<string>();
    for (const edge of spatialEdges) {
      if (!agents.has(edge.fromNode) || !agents.has(edge.toNode)
          || edge.fromNode === edge.toNode) {
        continue;
      }
      active.add(agents.get(edge.fromNode) || edge.fromNode);
      active.add(agents.get(edge.toNode) || edge.toNode);
    }
    return active.size;
  }, [spatialNodes, spatialEdges]);
  // The saved schema must contain exactly the canvas agents, so every card
  // has to be part of the drawn pass chain before a save can succeed.
  const spatialUnconnectedAgentCount = Math.max(
    0, spatialAgentCount - spatialActiveAgentCount);

  /** The saved experiment schema the Initiate button should select: the
   * last schema saved from this canvas, or the schema canvas itself when the
   * user opened one from the picker. A temporary draft is deliberately not
   * returned; it must be saved first. */
  const experimentSchemaHint = useMemo(() => {
    if (canvasView !== 'spatial' || !canvasPath) return '';
    const saved = savedSchemaPath[canvasPath];
    if (saved) return saved;
    if (draftSchemaPath[canvasPath]) return '';
    if (!canvasPath.startsWith('EXPERIMENTS/Schemas/')) return '';
    const entry = canvases.find(row => row.path === canvasPath);
    return entry?.draft ? '' : canvasPath;
  }, [canvasView, canvasPath, savedSchemaPath, draftSchemaPath, canvases]);

  useEffect(() => {
    onExperimentContextChange?.({
      active_schema: experimentSchemaHint || undefined,
      active_canvas: canvasView === 'spatial' && canvasPath
        ? canvasPath
        : undefined,
    });
  }, [
    experimentSchemaHint,
    canvasView,
    canvasPath,
    onExperimentContextChange,
  ]);
  const spatialCanvasForView = useMemo(
    () => (spatialCanvas ? { ...spatialCanvas, edges: spatialEdges } : null),
    [spatialCanvas, spatialEdges],
  );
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
  // Display and edit the spy's real note body, not the manifest's compact
  // network summary. Other network nodes keep their read-only run context.
  const selectedForInspector = selected && isSpySelected
    && networkSpyPrompt !== null
    ? { ...selected, systemPrompt: networkSpyPrompt }
    : selected;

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
    const res = await api.saveAgentPrompt(
      user, project, agentId, prompt,
      personaFolderRef.current || undefined);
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

  /** Create or update the experiment schema that mirrors this canvas.
   *
   *  Every connection change queues one write; the writes run in order and
   *  only the newest state reports. The temporary draft is still written, so
   *  a topology that cannot be promoted yet (an agent is not connected, or a
   *  hand-authored file owns the name) leaves something to inspect and fix.
   *  A generated run canvas is a read-only artifact: editing one updates its
   *  draft but never publishes a schema.
   */
  const autoSaveTopology = useCallback((
    sourceCanvas: string,
    allEdges: ObsidianCanvasEdge[],
  ): Promise<string | undefined> => {
    const seq = (autoSaveSeqRef.current[sourceCanvas] ?? 0) + 1;
    autoSaveSeqRef.current[sourceCanvas] = seq;
    const latest = () => autoSaveSeqRef.current[sourceCanvas] === seq;

    const task = async (): Promise<string | undefined> => {
      if (isGeneratedArtifactCanvas(sourceCanvas)) {
        const draft = await api.saveCanvasSchema(
          user, project, sourceCanvas, allEdges,
          personaFolderRef.current || undefined);
        if (latest() && draft.ok && draft.path) {
          setDraftSchemaPath(previous => (
            { ...previous, [sourceCanvas]: draft.path! }
          ));
        }
        return undefined;
      }
      // A schema the user named (or one discovered after a reload) keeps its
      // name; otherwise the backend derives the stable default.
      const savedName = schemaNameFromPath(
        savedSchemaPathRef.current[sourceCanvas] || '');
      const result = await api.autoSaveCanvasSchema(
        user, project, sourceCanvas, allEdges, savedName,
        personaFolderRef.current || undefined);
      // A manual Save bumps the sequence; a stale queued write must not put
      // its own path/counts back on screen.
      if (!latest()) return undefined;
      if (result.draft_path) {
        setDraftSchemaPath(previous => (
          { ...previous, [sourceCanvas]: result.draft_path! }
        ));
      }
      if (!result.ok || !result.path) {
        onLogRef.current?.(
          `Experiment schema not updated: `
          + `${result.error || 'the topology is not ready'}`
          + ` The previous schema was left unchanged.`,
          'warn',
        );
        return undefined;
      }
      setSavedSchemaPath(previous => (
        { ...previous, [sourceCanvas]: result.path! }
      ));
      onLogRef.current?.(
        `Experiment schema ready: ${result.path} `
        + `(${result.active_agents ?? result.nodes} agents, `
        + `${result.edges} connections`
        + `${result.overwritten ? ', updated' : ''}).`);
      return result.path;
    };

    const previous = autoSaveChainRef.current[sourceCanvas]
      ?? Promise.resolve<string | undefined>(undefined);
    const next = previous
      .then(task)
      .catch((err: unknown): string | undefined => {
        if (!latest()) return undefined;
        const message = err instanceof Error ? err.message : String(err);
        onLogRef.current?.(
          `Experiment schema write failed: ${message}`, 'warn');
        return undefined;
      });
    autoSaveChainRef.current[sourceCanvas] = next;
    return next;
  }, [user, project]);

  /** A connection was drawn on the spatial canvas. Add it to this session's
   *  edge set and materialize the whole schema as a marked draft canvas. */
  const createSpatialEdge = useCallback((edge: ObsidianCanvasEdge) => {
    if (!canvasPath || !spatialCanvas) return;
    const key = canvasEdgeKey(edge);
    if (spatialEdges.some(existing => canvasEdgeKey(existing) === key)) {
      onLogRef.current?.('That connection already exists.');
      return;
    }
    const nextExtra = [...(canvasExtraEdges[canvasPath] ?? []), edge];
    setCanvasEdgeRemovals(previous => {
      const current = previous[canvasPath] ?? EMPTY_EDGE_KEYS;
      if (!current.includes(key)) return previous;
      return {
        ...previous,
        [canvasPath]: current.filter(item => item !== key),
      };
    });
    setCanvasExtraEdges(previous => ({
      ...previous,
      [canvasPath]: [...(previous[canvasPath] ?? []), edge],
    }));
    // Rebuild the pair map with the drawn edge last: a redrawn source edge
    // can replace the authored sides/label.
    const merged = new Map<string, ObsidianCanvasEdge>();
    for (const existing of spatialCanvas.edges ?? EMPTY_CANVAS_EDGES) {
      merged.set(canvasEdgeKey(existing), existing);
    }
    for (const existing of nextExtra) {
      merged.set(canvasEdgeKey(existing), existing);
    }
    // Keep every earlier deletion out of the draft; only this connection is
    // being restored.
    const removed = new Set(activeCanvasEdgeRemovals);
    removed.delete(key);
    const allEdges = Array.from(merged.values())
      .filter(existing => !removed.has(canvasEdgeKey(existing)));
    onLogRef.current?.(
      `Connection drawn: ${edge.fromNode} → ${edge.toNode} `
      + `(${allEdges.length} total).`);
    autoSaveTopology(canvasPath, allEdges);
  }, [
    canvasPath,
    spatialCanvas,
    spatialEdges,
    canvasExtraEdges,
    activeCanvasEdgeRemovals,
    autoSaveTopology,
  ]);

  /** Remove a connection from the working schema. The authored canvas is
   *  untouched; the temporary schema on disk is updated immediately. */
  const deleteSpatialEdge = useCallback((edge: ObsidianCanvasEdge) => {
    if (!canvasPath) return;
    const key = canvasEdgeKey(edge);
    const remaining = spatialEdges.filter(
      existing => canvasEdgeKey(existing) !== key);
    setCanvasEdgeRemovals(previous => {
      const current = previous[canvasPath] ?? EMPTY_EDGE_KEYS;
      if (current.includes(key)) return previous;
      return { ...previous, [canvasPath]: [...current, key] };
    });
    setCanvasExtraEdges(previous => ({
      ...previous,
      [canvasPath]: (previous[canvasPath] ?? EMPTY_EDGE_KEYS)
        .filter(existing => canvasEdgeKey(existing) !== key),
    }));
    onLogRef.current?.(
      `Connection removed: ${edge.fromNode} → ${edge.toNode} `
      + `(${remaining.length} total).`);
    autoSaveTopology(canvasPath, remaining);
  }, [canvasPath, spatialEdges, autoSaveTopology]);

  const openSchemaSave = () => {
    if (!canvasPath || spatialAgentCount < 2) {
      onLogRef.current?.(
        'Add at least two agent cards before saving an experiment schema.',
        'warn',
      );
      return;
    }
    if (spatialUnconnectedAgentCount > 0) {
      onLogRef.current?.(
        `Connect every agent before saving: `
        + `${spatialUnconnectedAgentCount} of ${spatialAgentCount} `
        + `card(s) are not part of the pass chain.`,
        'warn',
      );
      return;
    }
    setSchemaSaveName(
      savedSchemaPath[canvasPath]
        ? schemaNameFromPath(savedSchemaPath[canvasPath])
        : defaultSchemaName(canvasPath),
    );
    setSchemaSaveError(null);
    setSchemaSaveOpen(true);
  };

  /** Promote the current topology to a durable experiment schema.
   *
   *  The saved schema keeps the canvas's whole agent set; the backend
   *  refuses an unconnected agent by name and never clobbers a hand-authored
   *  schema. The draft is always re-materialized first, so a save names the
   *  topology on screen rather than an older queued auto-save. */
  const saveExperimentSchema = async () => {
    if (!canvasPath || !spatialCanvas || schemaSaveBusy) return;
    const name = schemaSaveName.trim();
    if (!name) {
      setSchemaSaveError('Give the schema a name.');
      return;
    }
    setSchemaSaveBusy(true);
    setSchemaSaveError(null);
    // Supersede any queued auto-save so its (older) name/counts cannot
    // reappear while this explicit save is in flight.
    autoSaveSeqRef.current[canvasPath] =
      (autoSaveSeqRef.current[canvasPath] ?? 0) + 1;
    // Run behind any auto-save already in flight. Both paths write the same
    // draft file, so interleaving them could promote an older edge set than
    // the one on screen.
    const previous = autoSaveChainRef.current[canvasPath]
      ?? Promise.resolve<string | undefined>(undefined);
    const task = async (): Promise<string> => {
      const materialized = await api.saveCanvasSchema(
        user, project, canvasPath, spatialEdges,
        personaFolderRef.current || undefined);
      if (!materialized.ok || !materialized.path) {
        throw new Error(
          materialized.error || 'the temporary schema was not written');
      }
      const draftPath = materialized.path;
      setDraftSchemaPath(previousDrafts => (
        { ...previousDrafts, [canvasPath]: draftPath }
      ));
      let result = await api.saveExperimentSchema(
        user, project, draftPath, name, false,
        personaFolderRef.current || undefined);
      if (!result.ok && /confirm overwrite/i.test(result.error || '')
          && window.confirm(
            `Replace the existing generated schema "${name}"?`)) {
        result = await api.saveExperimentSchema(
          user, project, draftPath, name, true,
          personaFolderRef.current || undefined);
      }
      if (!result.ok || !result.path) {
        throw new Error(result.error || 'the schema was not saved');
      }
      setSavedSchemaPath(previousSaves => (
        { ...previousSaves, [canvasPath]: result.path! }
      ));
      setSchemaSaveOpen(false);
      onLogRef.current?.(
        `Saved experiment schema: ${result.path} `
        + `(${result.active_agents ?? result.nodes} agents, `
        + `${result.edges} connections`
        + `${result.overwritten ? ', replaced' : ''}).`);
      return result.path;
    };
    const run = previous.then(task);
    autoSaveChainRef.current[canvasPath] = run.catch(() => undefined);
    try {
      await run;
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : String(err);
      setSchemaSaveError(message);
      onLogRef.current?.(`Schema save failed: ${message}`, 'warn');
    } finally {
      setSchemaSaveBusy(false);
    }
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
      ? 'calc(100dvh - 1.5rem)'
      : stageHeight === null
        ? 'calc(100dvh - 19rem)'
        : `${stageHeight}px`,
  } as CSSProperties;

  const showStudio = hasGraph || canvasView === 'spatial';
  const graphSource = selectedTopology
    ? `topology:${selectedTopology}`
    : networkExperimentId;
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
        <div className="flex w-full flex-wrap items-center justify-start gap-2 [&_button]:min-h-11 sm:w-auto sm:justify-end lg:[&_button]:min-h-0">
          <button
            id="workflow-deliberation-toggle"
            type="button"
            onClick={() => requestExperimentTab('deliberation')}
            title="Open the experiment console at the deliberation tab"
            className="flex items-center gap-1.5 rounded-md border border-fuchsia-500/40 bg-fuchsia-500/10 px-2.5 py-1.5 text-[11px] font-semibold text-fuchsia-200 transition-colors hover:bg-fuchsia-500/20 cursor-pointer"
          >
            <FlaskConical className="w-3.5 h-3.5" />
            <span>Deliberation</span>
          </button>
          <button
            id="workflow-experiment-toggle"
            type="button"
            onClick={() => requestExperimentTab('setup')}
            title="Open the experiment setup table and topology runs"
            className="flex items-center gap-1.5 rounded-md border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-[11px] font-semibold text-amber-200 transition-colors hover:bg-amber-500/20 cursor-pointer"
          >
            <FlaskConical className="w-3.5 h-3.5" />
            <span>Experiments</span>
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
          <label className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950 px-2 py-1.5">
            <Network className="h-3.5 w-3.5 text-fuchsia-400" />
            <span className="text-[9px] uppercase tracking-wider text-slate-500 font-mono">
              Graph
            </span>
            <select
              id="workflow-network-select"
              value={graphSource}
              onChange={event => {
                const value = event.target.value;
                if (value.startsWith('topology:')) {
                  selectTopology(value.slice('topology:'.length));
                } else {
                  selectNetworkExperiment(value);
                }
              }}
              title="Choose the RDF source: the vault workflow, a topology demo, or a saved run"
              className="max-w-[250px] rounded border border-slate-700 bg-slate-900 px-1.5 py-1 text-[10px] text-slate-200"
            >
              <option value="">Vault workflow</option>
              {topologyDemos.length > 0 && (
                <optgroup label="Topology demos">
                  {topologyDemos.map(demo => (
                    <option
                      key={`topology:${demo.topology}`}
                      value={`topology:${demo.topology}`}
                    >
                      {demo.label} · {demo.num_agents} agents
                    </option>
                  ))}
                </optgroup>
              )}
              {networkExperiments.length > 0 && (
                <optgroup label="Saved runs">
                  {networkExperiments.map(network => (
                    <option
                      key={network.experiment_id}
                      value={network.experiment_id}
                    >
                      {network.experiment_id} · {network.nodes} agents
                    </option>
                  ))}
                </optgroup>
              )}
              {graphSource
                && !topologyDemos.some(demo =>
                  `topology:${demo.topology}` === graphSource)
                && !networkExperiments.some(network =>
                  network.experiment_id === graphSource)
                && (
                  <option value={graphSource}>{graphSource}</option>
                )}
            </select>
          </label>
          {isNetworkGraph && networkGraphMeta?.defaults && (
            <button
              type="button"
              id="workflow-start-diffusion"
              onClick={openDiffusion}
              disabled={diffusionRunning}
              title="Open the live multi-agent diffusion for the selected graph"
              className="flex items-center gap-1.5 rounded-md border border-amber-500/50 bg-amber-500/15 px-2.5 py-1.5 text-[11px] font-bold text-amber-100 transition-colors hover:bg-amber-500/25 disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer"
            >
              <Play className="h-3.5 w-3.5" />
              <span>{diffusionRunning ? 'Diffusing…' : 'Start diffusion'}</span>
            </button>
          )}
          {isNetworkGraph && networkGraphMeta?.log_path && (
            <button
              type="button"
              id="workflow-open-diffusion-log"
              onClick={() => {
                requestExperimentTab('logs');
              }}
              title="Open the diffusion log and its Apopsis table"
              className="flex items-center gap-1.5 rounded-md border border-sky-500/40 bg-sky-500/10 px-2.5 py-1.5 text-[11px] font-semibold text-sky-200 transition-colors hover:bg-sky-500/20 cursor-pointer"
            >
              <FileText className="h-3.5 w-3.5" />
              <span>Logs</span>
            </button>
          )}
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
              void loadNetworkExperiments();
              void loadTopologyDemos();
              setPrivateRefreshSeq(seq => seq + 1);
            }}
            disabled={isBusy}
            title="Re-read the selected persona folder and canvases"
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-fuchsia-600 px-3.5 py-2.5 text-xs font-semibold text-white shadow-lg shadow-fuchsia-600/20 transition-all hover:bg-fuchsia-500 active:scale-95 disabled:opacity-60 sm:w-auto cursor-pointer"
          >
            <RefreshCw className={`w-4 h-4 ${isBusy ? 'animate-spin' : ''}`} />
            <span>{isBusy ? 'Reading…' : 'Reload vault'}</span>
          </button>
        </div>
      </div>

      {(diffusionNotice || diffusionError) && (
        <div
          id="workflow-diffusion-status"
          className={`flex flex-wrap items-center gap-2 rounded-lg border px-3 py-2 text-xs ${
            diffusionError
              ? 'border-red-500/40 bg-red-500/10 text-red-200'
              : 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200'
          }`}
        >
          <AlertCircle className="h-3.5 w-3.5 shrink-0" />
          <span>{diffusionError ?? diffusionNotice}</span>
          {!diffusionError && networkGraphMeta?.log_path && (
            <button
              type="button"
              onClick={() => {
                requestExperimentTab('logs');
              }}
              className="ml-auto flex items-center gap-1 rounded-md border border-emerald-500/40 bg-emerald-500/10 px-2 py-1 text-[10px] font-semibold text-emerald-200 transition-colors hover:bg-emerald-500/20 cursor-pointer"
            >
              <FileText className="h-3 w-3" />
              Open Apopsis log
            </button>
          )}
        </div>
      )}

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
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs text-slate-400">Choose a persona folder:</span>
            <PersonaFolderPicker
              folders={personaFolders}
              value={personaFolder}
              defaultValue={defaultPersonaFolder}
              onChange={choosePersonaFolder}
              id="workflow-error-persona-folder"
              compact
            />
          </div>
          <div className="rounded-lg bg-slate-950 border border-slate-800 p-3">
            <p className="text-[11px] uppercase tracking-wider text-slate-500 font-mono">Expected location</p>
            <code className="text-xs text-slate-300 font-mono break-all">
              {project}/{personaFolder || defaultPersonaFolder}/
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
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs text-slate-400">Choose another persona folder:</span>
            <PersonaFolderPicker
              folders={personaFolders}
              value={personaFolder}
              defaultValue={defaultPersonaFolder}
              onChange={choosePersonaFolder}
              id="workflow-empty-persona-folder"
              compact
            />
          </div>
          <NoteTemplate onCopy={copyTemplate} copied={copied} />
        </div>
      )}

      {showStudio && (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <Stat
              icon={User}
              label={isNetworkGraph ? 'Network nodes' : 'Agents'}
              value={statAgents}
            />
            <Stat
              icon={ArrowRight}
              label={isNetworkGraph
                ? 'Neighbour links'
                : 'Data-flow edges'}
              value={statEdges}
            />
            <Stat
              icon={Layers}
              label={isNetworkGraph ? 'Clusters' : 'Pipelines'}
              value={isNetworkGraph
                ? (networkGraphMeta?.clusters ?? '—')
                : statPipelines}
            />
            <Stat
              icon={canvasView === 'spatial' ? LayoutGrid : FolderTree}
              label={canvasView === 'spatial'
                ? 'Canvas nodes'
                : (isNetworkGraph ? 'Final coverage' : 'Vault')}
              value={canvasView === 'spatial'
                ? spatialNodes.length
                : (isNetworkGraph
                  ? (networkGraphMeta?.final_coverage == null
                    ? '—'
                    : `${(networkGraphMeta.final_coverage * 100).toFixed(1)}%`)
                  : (personaFolder || defaultPersonaFolder))}
            />
          </div>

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
                      ? 'fixed inset-0 z-[90] h-dvh w-full overflow-auto bg-slate-950 p-3 pb-[max(0.75rem,env(safe-area-inset-bottom))]'
                      : ''
                  }`}
                >
              <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden flex flex-col min-h-[560px] xl:min-h-0 xl:flex-1 xl:min-w-0 xl:h-[var(--stage-height)]">
                <div className="px-4 py-2.5 border-b border-slate-800 flex items-center justify-between gap-3">
                  <span className="text-xs font-semibold text-slate-200 flex items-center gap-2">
                    <Activity className="w-3.5 h-3.5 text-fuchsia-400" />
                    {networkGraphMeta?.topology_label
                      ? `${networkGraphMeta.topology_label} experiment`
                      : isNetworkGraph
                        ? 'Network experiment'
                        : 'Pipeline canvas'}
                  </span>
                  <div className="flex items-center gap-2">
                    <span className="text-[10px] font-mono text-slate-500">
                      {graph.nodes.length}{' '}
                      {isNetworkGraph ? 'nodes' : 'agents'} ·{' '}
                      {graph.edges.length}{' '}
                      {isNetworkGraph ? 'neighbour links' : 'links'}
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
                {isNetworkGraph && networkGraphMeta && (
                  <div className="px-4 py-1.5 border-b border-slate-800 flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] font-mono text-slate-400">
                    <span className="text-fuchsia-300">
                      {networkGraphMeta.topology_label}
                    </span>
                    <span className="text-slate-500">
                      {networkGraphMeta.experiment_id}
                    </span>
                    <span>clusters {networkGraphMeta.clusters}</span>
                    <span>rounds {networkGraphMeta.rounds}</span>
                    <span>
                      coverage{' '}
                      {networkGraphMeta.final_coverage == null
                        ? '—'
                        : `${(networkGraphMeta.final_coverage * 100).toFixed(1)}%`}
                    </span>
                    <span>
                      clustering{' '}
                      {metricText(networkGraphMeta.metrics.clustering)}
                    </span>
                    <span>
                      avg path{' '}
                      {metricText(networkGraphMeta.metrics.average_shortest_path)}
                    </span>
                    <span>
                      bridges{' '}
                      {metricText(networkGraphMeta.metrics.shortcuts)}
                    </span>
                    {networkGraphMeta.analog && (
                      <span className="text-slate-500">
                        {networkGraphMeta.analog}
                      </span>
                    )}
                  </div>
                )}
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
                selected={selectedForInspector}
                user={user}
                project={project}
                personaFolder={personaFolder || undefined}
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
                onSavePrompt={
                  !isNetworkGraph && selectedForInspector
                    ? prompt => saveAgentPrompt(
                        selectedForInspector.id, prompt)
                    : isSpySelected && networkSpyPrompt !== null
                      ? async prompt => {
                          await saveAgentPrompt(SPY_AGENT_ID, prompt);
                          setNetworkSpyPrompt(prompt);
                        }
                      : undefined
                }
                onLog={onLog}
                isMinimized={isChatMinimized}
                onToggleMinimize={() =>
                  setIsChatMinimized(previous => !previous)}
                className="w-full min-h-[420px] xl:min-h-0 xl:h-[var(--stage-height)] xl:w-[var(--inspector-width)] xl:shrink-0"
              >
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
                  <span className="text-[10px] font-mono uppercase tracking-wider text-slate-500">
                    Chat agents
                  </span>
                  <PersonaFolderPicker
                    folders={personaFolders}
                    value={personaFolder}
                    defaultValue={defaultPersonaFolder}
                    onChange={choosePersonaFolder}
                    id="workflow-rdf-persona-folder"
                    compact
                  />
                </div>
              </WorkflowAgentInspector>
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
                <PersonaFolderPicker
                  folders={personaFolders}
                  value={personaFolder}
                  defaultValue={defaultPersonaFolder}
                  onChange={choosePersonaFolder}
                  id="workflow-spatial-persona-folder"
                  compact
                />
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
                    ? 'fixed inset-0 z-[90] h-dvh w-full p-3 pb-[max(0.75rem,env(safe-area-inset-bottom))]'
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
                          personaFolder={personaFolder || undefined}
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
                            {entry.name}
                            {entry.draft ? ' (temporary)' : ''}
                            {entry.error ? ' (invalid)' : ''}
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
                    {canvasPath && draftSchemaPath[canvasPath] && (
                      <span
                        id="spatial-draft-schema"
                        title={`${draftSchemaPath[canvasPath]} — temporary schema; an experiment schema is written automatically once every agent is connected`}
                        className="max-w-[220px] truncate rounded-md border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 text-[9px] font-mono text-emerald-300"
                      >
                        temporary:{' '}
                        {draftSchemaPath[canvasPath].split('/').pop()}
                      </span>
                    )}
                    {canvasPath && savedSchemaPath[canvasPath] && (
                      <span
                        id="spatial-saved-schema"
                        title={`${savedSchemaPath[canvasPath]} — experiment schema for this canvas`}
                        className="max-w-[220px] truncate rounded-md border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 text-[9px] font-mono text-amber-300"
                      >
                        schema:{' '}
                        {savedSchemaPath[canvasPath].split('/').pop()}
                      </span>
                    )}
                    <button
                      type="button"
                      id="spatial-save-schema"
                      onClick={openSchemaSave}
                      disabled={spatialAgentCount < 2
                        || spatialUnconnectedAgentCount > 0}
                      title={spatialAgentCount < 2
                        ? 'Add at least two agent cards first'
                        : spatialUnconnectedAgentCount > 0
                          ? `Connect every agent first (${spatialUnconnectedAgentCount} `
                            + `of ${spatialAgentCount} not connected)`
                          : 'Save the canvas topology as an experiment schema '
                            + '(the canvas agent set is the schema cast)'}
                      className="flex items-center gap-1 rounded-md border border-emerald-500/40 bg-emerald-500/10 px-2 py-1.5 text-[10px] font-semibold text-emerald-200 transition-colors hover:bg-emerald-500/20 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      <Save className="h-3 w-3" />
                      <span>Save schema</span>
                    </button>
                    {schemaSaveOpen && (
                      <form
                        id="spatial-schema-save-form"
                        onSubmit={event => {
                          event.preventDefault();
                          void saveExperimentSchema();
                        }}
                        className="flex flex-wrap items-center gap-1 rounded-md border border-emerald-500/40 bg-emerald-950/40 px-1.5 py-1"
                      >
                        <input
                          id="spatial-schema-name"
                          value={schemaSaveName}
                          onChange={event => setSchemaSaveName(event.target.value)}
                          autoFocus
                          aria-label="Experiment schema name"
                          placeholder="schema name"
                          className="w-36 rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-[10px] font-mono text-slate-100 focus:border-emerald-500/60 focus:outline-none"
                        />
                        <span
                          title="The saved schema contains exactly the canvas's agent cards"
                          className="text-[9px] font-mono text-emerald-300/80"
                        >
                          {spatialAgentCount} agents
                        </span>
                        <button
                          type="submit"
                          disabled={schemaSaveBusy}
                          className="rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 text-[9px] font-semibold text-emerald-200 hover:bg-emerald-500/25 disabled:cursor-wait disabled:opacity-50"
                        >
                          {schemaSaveBusy ? 'Saving…' : 'Save'}
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setSchemaSaveOpen(false);
                            setSchemaSaveError(null);
                          }}
                          title="Cancel"
                          className="rounded px-1 py-0.5 text-[10px] text-slate-400 hover:bg-slate-800 hover:text-white"
                        >
                          ×
                        </button>
                        {schemaSaveError && (
                          <span
                            title={schemaSaveError}
                            className="max-w-[240px] truncate text-[9px] font-mono text-rose-300"
                          >
                            {schemaSaveError}
                          </span>
                        )}
                      </form>
                    )}
                    <button
                      type="button"
                      id="experiment-open"
                      onClick={() => {
                        void (async () => {
                          // The normal case is already auto-saved. If a
                          // queued save has not landed yet (or the canvas
                          // just became complete), write it now and wait, so
                          // the console can select it on open.
                          let schemaPath = experimentSchemaHint;
                          if (!schemaPath && canvasPath
                              && spatialAgentCount >= 2
                              && spatialUnconnectedAgentCount === 0) {
                            schemaPath = (await autoSaveTopology(
                              canvasPath, spatialEdges)) || '';
                          }
                          if (!schemaPath && canvasPath) {
                            if (spatialAgentCount < 2
                                || spatialUnconnectedAgentCount > 0) {
                              onLogRef.current?.(
                                'This topology is not a complete pass chain '
                                + 'yet. Connect every agent to create the '
                                + 'experiment schema automatically.',
                                'warn');
                            } else if (draftSchemaPath[canvasPath]) {
                              onLogRef.current?.(
                                'The experiment schema could not be created; '
                                + 'see the warning above. The temporary '
                                + 'draft is still available.',
                                'warn');
                            }
                          }
                          requestExperimentTab('setup');
                        })();
                      }}
                      title={experimentSchemaHint
                        ? `Open the deliberation setup with ${experimentSchemaHint.split('/').pop()} selected`
                        : "Run the selected scenario's cast along its canvas pass chain"}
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
                      title="Restore the positions and sizes authored in the .canvas file"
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
                            canvas={spatialCanvasForView ?? spatialCanvas}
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
                                  personaFolder={personaFolder || undefined}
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
                                  onSavePrompt={
                                    agent.id === SPY_AGENT_ID
                                      ? prompt => saveAgentPrompt(
                                          SPY_AGENT_ID, prompt)
                                      : undefined
                                  }
                                />
                              );
                            }}
                            onMoveNodes={moveSpatialNodes}
                            onCreateEdge={createSpatialEdge}
                            onDeleteEdge={deleteSpatialEdge}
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
                            <code className="font-mono text-slate-400">{personaFolder || defaultPersonaFolder}</code>{' '}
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
                        personaFolder={personaFolder || undefined}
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
      <ExperimentConsole
        open={experimentOpen}
        user={user}
        project={project}
        personaFolder={personaFolder || undefined}
        onClose={() => setExperimentOpen(false)}
        onLog={onLog}
        topologyDefaults={networkGraphMeta?.defaults ?? null}
        requestedTab={experimentTabRequest ?? undefined}
        requestedTabSeq={experimentTabRequestSeq}
        initialSchemaPath={experimentSchemaHint || undefined}
        studioHandoff={studioHandoff}
        diffusion={diffusionLaunch}
        onDiffusionFinal={handleDiffusionFinal}
        onOpenNetworkRdf={experimentId => {
          setExperimentOpen(false);
          void loadNetworkExperiments();
          selectNetworkExperiment(experimentId);
        }}
        onOpenNetworkCanvas={path => {
          setExperimentOpen(false);
          setCanvasView('spatial');
          void loadSpatialCanvas(path);
        }}
      />
    </div>
  );
}
