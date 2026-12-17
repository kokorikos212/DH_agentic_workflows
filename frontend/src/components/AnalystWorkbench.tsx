import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type FormEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  Bot,
  Brain,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Circle,
  Download,
  Eraser,
  FileJson,
  FileSpreadsheet,
  Gauge,
  GripHorizontal,
  GripVertical,
  Loader2,
  Maximize2,
  MessageSquare,
  Minimize2,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  RotateCcw,
  Search,
  Send,
  Sparkles,
  Square,
  Table2,
  Tags,
  Terminal,
  User,
  Wrench,
  Zap,
} from 'lucide-react';

import {
  api,
  type AgentStreamFinal,
  type AgentTelemetryEvent,
  type AgentToolCallResult,
  type CorpusSearchHit,
  type NlpAnalysisBundle,
  type NlpEntityLabel,
  type NlpEntitySpan,
} from '../api';
import { SESSION_ENDED_EVENT } from '../apiConfig';
import AnnotatedTranscript, { type EntityFilter } from './AnnotatedTranscript';
import {
  MISSING_BASELINE_TOOLTIP,
  countStylometrySpeakers,
  formatDelta,
} from './nlpFormat';

export { formatDelta } from './nlpFormat';

export interface AnalystTarget {
  speechIds: string[];
  label: string;
  agentIds?: string[];
  query?: string;
  /** Increments when the same target is sent again from the search panel. */
  nonce?: number;
}

interface AnalystWorkbenchProps {
  userId: string;
  projectId: string;
  target?: AnalystTarget | null;
  onUseSpeech?: (text: string, label: string) => void;
}

type AgentMode = 'analyst' | 'supervisor';
type EntitySort = 'count' | 'entity' | 'label' | 'confidence';

const LAYOUT_STORAGE_KEY = 'talos.nlpLab.layout.v1';

interface LabLayout {
  giniExpanded: boolean;
  giniHeight: number;
  filterCollapsed: boolean;
  stylometryCollapsed: boolean;
  entitiesCollapsed: boolean;
  focusMode: boolean;
  telemetryOpen: boolean;
  splitX: number;
  splitY: number;
}

const ENTITY_FILTERS: EntityFilter[] = [
  'ALL', 'PER', 'ORG', 'LOC', 'LAW', 'NUM',
];

const DEFAULT_LAYOUT: LabLayout = {
  giniExpanded: true,
  giniHeight: 230,
  filterCollapsed: false,
  stylometryCollapsed: false,
  entitiesCollapsed: false,
  focusMode: false,
  telemetryOpen: false,
  splitX: 0.55,
  splitY: 0.55,
};

function clamp(value: number, minimum: number, maximum: number): number {
  return Math.max(minimum, Math.min(maximum, value));
}

function loadLayout(): LabLayout {
  if (typeof window === 'undefined') return { ...DEFAULT_LAYOUT };
  try {
    const parsed = JSON.parse(
      window.localStorage.getItem(LAYOUT_STORAGE_KEY) || '{}',
    ) as Partial<LabLayout>;
    return {
      ...DEFAULT_LAYOUT,
      ...parsed,
      giniHeight: clamp(Number(parsed.giniHeight) || DEFAULT_LAYOUT.giniHeight, 96, 640),
      splitX: clamp(Number(parsed.splitX) || DEFAULT_LAYOUT.splitX, 0.25, 0.75),
      splitY: clamp(Number(parsed.splitY) || DEFAULT_LAYOUT.splitY, 0.2, 0.8),
    };
  } catch {
    return { ...DEFAULT_LAYOUT };
  }
}

interface AnalystMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  toolCalls?: AgentToolCallResult[];
  error?: boolean;
  streaming?: boolean;
}

const ENTITY_TONE: Record<NlpEntityLabel, {
  badge: string;
  mark: string;
  dot: string;
  label: string;
}> = {
  PER: {
    badge: 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200',
    mark: 'bg-cyan-500/20 text-cyan-100 decoration-cyan-400/60',
    dot: 'bg-cyan-400',
    label: 'Person',
  },
  ORG: {
    badge: 'border-violet-500/40 bg-violet-500/10 text-violet-200',
    mark: 'bg-violet-500/20 text-violet-100 decoration-violet-400/60',
    dot: 'bg-violet-400',
    label: 'Organisation',
  },
  LOC: {
    badge: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200',
    mark: 'bg-emerald-500/20 text-emerald-100 decoration-emerald-400/60',
    dot: 'bg-emerald-400',
    label: 'Location',
  },
  LAW: {
    badge: 'border-amber-500/40 bg-amber-500/10 text-amber-200',
    mark: 'bg-amber-500/20 text-amber-100 decoration-amber-400/60',
    dot: 'bg-amber-400',
    label: 'Law / measure',
  },
  NUM: {
    badge: 'border-rose-500/40 bg-rose-500/10 text-rose-200',
    mark: 'bg-rose-500/20 text-rose-100 decoration-rose-400/60',
    dot: 'bg-rose-400',
    label: 'Number / date',
  },
};

const EVENT_STYLE: Record<string, {
  icon: typeof Activity;
  tone: string;
  rail: string;
}> = {
  thought: { icon: Brain, tone: 'text-sky-300', rail: 'bg-sky-500/60' },
  tool_call: { icon: Wrench, tone: 'text-violet-300', rail: 'bg-violet-500/60' },
  tool_result: { icon: Check, tone: 'text-emerald-300', rail: 'bg-emerald-500/60' },
  warning: { icon: AlertTriangle, tone: 'text-amber-300', rail: 'bg-amber-500/60' },
  error: { icon: AlertTriangle, tone: 'text-red-300', rail: 'bg-red-500/60' },
  metric: { icon: Gauge, tone: 'text-cyan-300', rail: 'bg-cyan-500/60' },
};

function nextId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

function formatMs(value: number | undefined): string {
  if (value === undefined || !Number.isFinite(value)) return '—';
  if (value < 1000) return `${Math.round(value)} ms`;
  return `${(value / 1000).toFixed(1)} s`;
}

function formatNumber(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return '—';
  }
  return value.toLocaleString('en-GB', {
    maximumFractionDigits: digits,
    minimumFractionDigits: 0,
  });
}

function parseAgentIds(raw: string): string[] {
  return Array.from(new Set(
    raw
      .split(/[,\s]+/)
      .map(item => item.trim())
      .filter(Boolean),
  ));
}

function eventDetail(event: AgentTelemetryEvent): string {
  const detail = event.detail;
  if (!detail) return '';
  const parts = Object.entries(detail)
    .slice(0, 4)
    .map(([key, value]) => {
      if (typeof value === 'string') {
        return `${key}: ${value.length > 120 ? `${value.slice(0, 117)}…` : value}`;
      }
      if (Array.isArray(value)) {
        return `${key}: [${value.slice(0, 4).map(item => String(item)).join(', ')}]`;
      }
      if (value && typeof value === 'object') {
        return `${key}: ${JSON.stringify(value).slice(0, 120)}`;
      }
      return `${key}: ${String(value)}`;
    });
  return parts.join(' · ');
}

/**
 * Wrap known bundle entities in coloured marks without injecting HTML.
 * Matching is token-ish: at each position we take the longest known surface
 * form. That keeps the chat annotation deterministic and XSS-safe even when
 * the model or a speech contains angle brackets.
 */
function AnnotatedChatText({
  text,
  entities,
}: {
  text: string;
  entities: NlpEntitySpan[];
}) {
  const nodes = useMemo(() => {
    const labels = new Map<string, NlpEntityLabel>();
    const sorted = [...entities]
      .filter(entity => entity.text.trim().length >= 2)
      .sort((a, b) => b.text.length - a.text.length);
    for (const entity of sorted) {
      const key = entity.text.trim().toLocaleLowerCase();
      if (!labels.has(key)) labels.set(key, entity.label);
    }
    if (!labels.size) return [text];
    const needles = Array.from(labels.keys());
    const lowered = text.toLocaleLowerCase();
    const out: ReactNode[] = [];
    let cursor = 0;
    let plainStart = 0;
    let markIndex = 0;
    while (cursor < text.length) {
      let match: string | null = null;
      for (const needle of needles) {
        if (lowered.startsWith(needle, cursor)) {
          match = needle;
          break;
        }
      }
      if (!match) {
        cursor += 1;
        continue;
      }
      if (cursor > plainStart) out.push(text.slice(plainStart, cursor));
      const label = labels.get(match) ?? 'ORG';
      out.push(
        <mark
          key={`chat-mark-${markIndex}`}
          className={`rounded px-0.5 underline decoration-dotted underline-offset-2 ${ENTITY_TONE[label].mark}`}
          title={ENTITY_TONE[label].label}
        >
          {text.slice(cursor, cursor + match.length)}
        </mark>,
      );
      markIndex += 1;
      cursor += match.length;
      plainStart = cursor;
    }
    if (plainStart < text.length) out.push(text.slice(plainStart));
    return out;
  }, [text, entities]);

  return <>{nodes}</>;
}

function TelemetryRow({ event, index }: { event: AgentTelemetryEvent; index: number }) {
  const style = EVENT_STYLE[event.event_type] ?? EVENT_STYLE.metric;
  const Icon = style.icon;
  const detail = eventDetail(event);
  return (
    <li className="group relative flex gap-2.5 pl-1">
      <span className={`absolute left-[15px] top-5 h-[calc(100%-12px)] w-px ${index === 0 ? 'bg-transparent' : 'bg-slate-800'}`} />
      <span className={`relative z-10 mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-slate-700 bg-slate-950 ${style.tone}`}>
        <Icon className="h-3 w-3" />
      </span>
      <div className="min-w-0 flex-1 pb-2.5">
        <div className="flex items-start justify-between gap-2">
          <span className="min-w-0 truncate text-[11px] font-medium text-slate-200">
            {event.label}
          </span>
          <span className="shrink-0 font-mono text-[9px] text-slate-500">
            {formatMs(event.elapsed_ms)}
          </span>
        </div>
        <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[9px] uppercase tracking-wide text-slate-500">
          <span className={`h-1.5 w-1.5 rounded-full ${style.rail}`} />
          {event.event_type.replace('_', ' ')}
        </div>
        {detail && (
          <p className="mt-1 break-words font-mono text-[10px] leading-relaxed text-slate-500">
            {detail}
          </p>
        )}
      </div>
    </li>
  );
}

function csvEscape(value: unknown): string {
  const text = String(value ?? '');
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

function csv(rows: unknown[][]): string {
  return rows.map(row => row.map(csvEscape).join(',')).join('\n');
}

function download(filename: string, mime: string, content: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export default function AnalystWorkbench({
  userId,
  projectId,
  target,
  onUseSpeech,
}: AnalystWorkbenchProps) {
  const [query, setQuery] = useState('');
  const [agentIdsInput, setAgentIdsInput] = useState('');
  const [scopeSpeechIds, setScopeSpeechIds] = useState<string[]>([]);
  const [scopeLabel, setScopeLabel] = useState('');
  const [bundle, setBundle] = useState<NlpAnalysisBundle | null>(null);
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [analysisError, setAnalysisError] = useState('');
  const [selectedEntity, setSelectedEntity] = useState<string>('');
  const [activeSpeechId, setActiveSpeechId] = useState('');
  const [layout, setLayout] = useState<LabLayout>(loadLayout);
  const [entityFilter, setEntityFilter] = useState<EntityFilter>('ALL');
  const [speakerFilter, setSpeakerFilter] = useState('');
  const [entitySort, setEntitySort] = useState<EntitySort>('count');
  const workspaceRef = useRef<HTMLDivElement | null>(null);
  const giniRef = useRef<HTMLDivElement | null>(null);
  const chatInputRef = useRef<HTMLTextAreaElement | null>(null);
  const dragRafRef = useRef<number | null>(null);
  const dragValueRef = useRef<number | null>(null);
  const dragKindRef = useRef<'splitX' | 'splitY' | 'gini' | null>(null);

  const [messages, setMessages] = useState<AnalystMessage[]>([]);
  const [chatInput, setChatInput] = useState('');
  const [isChatBusy, setIsChatBusy] = useState(false);
  const [deepThought, setDeepThought] = useState(true);
  const [agentMode, setAgentMode] = useState<AgentMode>('analyst');
  const [events, setEvents] = useState<AgentTelemetryEvent[]>([]);
  const [runStatus, setRunStatus] = useState<'idle' | 'running' | 'done' | 'error'>('idle');
  const [cellId, setCellId] = useState('');
  const [lastRunMs, setLastRunMs] = useState<number | undefined>(undefined);
  const abortRef = useRef<AbortController | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const targetNonce = target?.nonce ?? 0;

  useEffect(() => {
    const stop = () => abortRef.current?.abort();
    window.addEventListener(SESSION_ENDED_EVENT, stop);
    return () => {
      window.removeEventListener(SESSION_ENDED_EVENT, stop);
      stop();
    };
  }, []);

  const agentIds = useMemo(() => parseAgentIds(agentIdsInput), [agentIdsInput]);
  const entities = bundle?.entities ?? [];
  const activeSpeech = useMemo(() => {
    if (!bundle?.annotated_speeches?.length) return null;
    return bundle.annotated_speeches.find(item => item.speech_id === activeSpeechId)
      ?? bundle.annotated_speeches[0];
  }, [bundle, activeSpeechId]);
  const activeSpeechEntities = useMemo(() => (
    activeSpeech
      ? (bundle?.entities ?? []).filter(
          entity => entity.speech_id === activeSpeech.speech_id)
      : []
  ), [activeSpeech, bundle?.entities]);

  useEffect(() => {
    // Debounce persistence so a 60fps drag does not synchronously hit
    // localStorage on every animation frame.
    const timer = window.setTimeout(() => {
      try {
        window.localStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(layout));
      } catch {
        // Private mode or a blocked storage quota must not break the lab.
      }
    }, 180);
    return () => window.clearTimeout(timer);
  }, [layout]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (!event.altKey || event.ctrlKey || event.metaKey) return;
      const target = event.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase() ?? '';
      if (tag === 'input' || tag === 'textarea' || tag === 'select'
          || target?.isContentEditable) {
        return;
      }
      const key = event.key.toLowerCase();
      if (key === 'g') {
        event.preventDefault();
        setLayout(previous => ({ ...previous, giniExpanded: !previous.giniExpanded }));
      } else if (key === 'f') {
        event.preventDefault();
        setLayout(previous => ({ ...previous, filterCollapsed: !previous.filterCollapsed }));
      } else if (key === '1') {
        event.preventDefault();
        setLayout(previous => ({ ...previous, stylometryCollapsed: !previous.stylometryCollapsed }));
      } else if (key === '2') {
        event.preventDefault();
        setLayout(previous => ({ ...previous, entitiesCollapsed: !previous.entitiesCollapsed }));
      } else if (key === '3') {
        event.preventDefault();
        setLayout(previous => ({ ...previous, focusMode: !previous.focusMode }));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const scheduleDrag = useCallback((
    kind: 'splitX' | 'splitY' | 'gini',
    value: number,
  ) => {
    dragKindRef.current = kind;
    dragValueRef.current = value;
    if (dragRafRef.current !== null) return;
    dragRafRef.current = window.requestAnimationFrame(() => {
      dragRafRef.current = null;
      const nextKind = dragKindRef.current;
      const nextValue = dragValueRef.current;
      if (nextKind === null || nextValue === null) return;
      setLayout(previous => (
        nextKind === 'gini'
          ? { ...previous, giniHeight: nextValue }
          : nextKind === 'splitX'
            ? { ...previous, splitX: nextValue }
            : { ...previous, splitY: nextValue }
      ));
    });
  }, []);

  const beginColumnResize = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    const workspace = workspaceRef.current;
    if (!workspace) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    const rect = workspace.getBoundingClientRect();
    const minLeft = Math.min(0.7, 320 / Math.max(rect.width, 1));
    const minRight = Math.min(0.7, 360 / Math.max(rect.width, 1));
    const move = (moveEvent: PointerEvent) => {
      const ratio = (moveEvent.clientX - rect.left) / Math.max(rect.width, 1);
      scheduleDrag('splitX', clamp(ratio, minLeft, Math.max(minLeft, 1 - minRight)));
    };
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  }, [scheduleDrag]);

  const beginRowResize = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    const column = event.currentTarget.parentElement;
    if (!column) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    const rect = column.getBoundingClientRect();
    const minRatio = Math.min(0.45, 120 / Math.max(rect.height, 1));
    const move = (moveEvent: PointerEvent) => {
      const ratio = (moveEvent.clientY - rect.top) / Math.max(rect.height, 1);
      scheduleDrag('splitY', clamp(ratio, minRatio, Math.max(minRatio, 1 - minRatio)));
    };
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  }, [scheduleDrag]);

  const beginGiniResize = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    const startY = event.clientY;
    const startHeight = layout.giniHeight;
    const maximum = Math.min(640, Math.round(window.innerHeight * 0.45));
    const move = (moveEvent: PointerEvent) => {
      scheduleDrag('gini', clamp(
        startHeight + (moveEvent.clientY - startY), 96, maximum));
    };
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  }, [layout.giniHeight, scheduleDrag]);

  const resetLayout = useCallback(() => {
    setLayout({ ...DEFAULT_LAYOUT });
  }, []);

  const speechList = bundle?.annotated_speeches ?? [];
  const speechIndex = activeSpeech
    ? speechList.findIndex(item => item.speech_id === activeSpeech.speech_id)
    : -1;

  const stepSpeech = useCallback((direction: -1 | 1) => {
    if (!speechList.length) return;
    const current = speechIndex < 0 ? 0 : speechIndex;
    const next = Math.max(0, Math.min(
      speechList.length - 1, current + direction));
    setActiveSpeechId(speechList[next].speech_id);
  }, [speechIndex, speechList]);

  const speakerOptions = useMemo(() => {
    const values = new Set<string>();
    for (const row of bundle?.stylometry ?? []) {
      for (const cell of row.values) values.add(cell.display_name);
    }
    for (const speech of bundle?.annotated_speeches ?? []) {
      if (speech.speaker_name) values.add(speech.speaker_name);
    }
    return Array.from(values).sort((left, right) => left.localeCompare(right));
  }, [bundle]);

  const filteredEntityRows = useMemo(() => {
    const rows = (bundle?.entity_table ?? []).filter(row => {
      if (entityFilter !== 'ALL' && row.label !== entityFilter) return false;
      if (speakerFilter && !row.speakers.includes(speakerFilter)) return false;
      return true;
    });
    return [...rows].sort((left, right) => {
      if (entitySort === 'entity') return left.text.localeCompare(right.text);
      if (entitySort === 'label') return left.label.localeCompare(right.label);
      if (entitySort === 'confidence') {
        const confidence = (row: typeof left) => (
          Math.max(0, ...(bundle?.entities ?? [])
            .filter(entity => entity.label === row.label && entity.text === row.text)
            .map(entity => entity.confidence))
        );
        return confidence(right) - confidence(left);
      }
      return right.count - left.count;
    });
  }, [bundle, entityFilter, entitySort, speakerFilter]);

  const filteredStylometry = useMemo(() => (
    (bundle?.stylometry ?? [])
      .map(row => ({
        ...row,
        values: speakerFilter
          ? row.values.filter(cell => (
              cell.display_name === speakerFilter
              || cell.speaker_id === speakerFilter))
          : row.values,
      }))
      .filter(row => row.values.length > 0)
  ), [bundle, speakerFilter]);

  const topDeltaChips = useMemo(() => {
    const activeSpeakerName = speakerFilter || activeSpeech?.speaker_name || '';
    const cells = (bundle?.stylometry ?? []).flatMap(row => (
      row.values
        .filter(cell => (!activeSpeakerName
          || cell.display_name === activeSpeakerName
          || cell.speaker_id === activeSpeakerName))
        .filter(cell => cell.delta !== null && cell.baseline !== null)
        .map(cell => ({
          label: row.label,
          delta: cell.delta as number,
          value: cell.value,
        }))
    ));
    if (!cells.length) return [];
    return [...cells]
      .sort((left, right) => Math.abs(right.delta) - Math.abs(left.delta))
      .slice(0, 2)
      .map(cell => `${cell.label} ${formatDelta(cell.delta)}`);
  }, [activeSpeech?.speaker_name, bundle, speakerFilter]);

  const entityConfidence = useCallback((row: {
    label: string;
    text: string;
  }) => {
    const matches = (bundle?.entities ?? []).filter(entity => (
      entity.label === row.label && entity.text === row.text
    ));
    return matches.length
      ? Math.max(...matches.map(entity => entity.confidence))
      : 0;
  }, [bundle?.entities]);

  const focusEntity = useCallback((row: {
    label: string;
    text: string;
    speech_ids: string[];
  }) => {
    if (!bundle) return;
    const targetSpeech = row.speech_ids.find(id => (
      bundle.annotated_speeches.some(speech => speech.speech_id === id)
    )) ?? activeSpeech?.speech_id;
    const anchor = bundle.entities.find(entity => (
      entity.speech_id === targetSpeech
      && entity.label === row.label
      && entity.text === row.text
    ));
    setSelectedEntity(`${row.label}:${row.text}`);
    if (targetSpeech && targetSpeech !== activeSpeech?.speech_id) {
      setActiveSpeechId(targetSpeech);
    }
    if (anchor === undefined) return;
    window.setTimeout(() => {
      const mark = document.querySelector<HTMLElement>(
        `#analyst-transcript [data-start="${anchor.start}"]`,
      );
      if (!mark) return;
      mark.scrollIntoView({ behavior: 'smooth', block: 'center' });
      mark.classList.remove('nlp-entity-flash');
      void mark.offsetWidth;
      mark.classList.add('nlp-entity-flash');
      window.setTimeout(() => mark.classList.remove('nlp-entity-flash'), 900);
    }, 120);
  }, [activeSpeech?.speech_id, bundle]);

  useEffect(() => {
    if (activeSpeech && activeSpeech.speech_id !== activeSpeechId) {
      setActiveSpeechId(activeSpeech.speech_id);
    }
  }, [activeSpeech, activeSpeechId]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ block: 'end' });
  }, [messages, events.length]);

  const loadBundle = useCallback(async (
    promise: Promise<NlpAnalysisBundle>,
    toolName = 'inspect_speech_nlp',
    requested: Record<string, unknown> = {},
  ) => {
    setAnalysisLoading(true);
    setAnalysisError('');
    setSelectedEntity('');
    const startedAt = performance.now();
    const timestamp = new Date().toISOString();
    setRunStatus('running');
    setLastRunMs(undefined);
    setCellId(current => current || 'screen2-nlp-workbench');
    setEvents(previous => [
      ...previous.slice(-80),
      {
        timestamp,
        agent_id: 'gini_chat_analyst',
        task_id: 'screen2-nlp-workbench',
        event_type: 'thought',
        label: 'Screen-2 NLP analysis requested',
        detail: requested,
        elapsed_ms: 0,
      },
      {
        timestamp,
        agent_id: 'gini_chat_analyst',
        task_id: 'screen2-nlp-workbench',
        event_type: 'tool_call',
        label: toolName,
        detail: requested,
        elapsed_ms: 1,
      },
    ]);
    try {
      const response = await promise;
      if (!response.ok) {
        throw new Error(response.error || 'The NLU analysis could not run.');
      }
      const elapsed = Math.round(performance.now() - startedAt);
      setBundle(response);
      setActiveSpeechId(response.annotated_speeches?.[0]?.speech_id ?? '');
      setEvents(previous => [
        ...previous,
        {
          timestamp: new Date().toISOString(),
          agent_id: 'gini_chat_analyst',
          task_id: 'screen2-nlp-workbench',
          event_type: 'tool_result',
          label: `${toolName} completed`,
          detail: {
            speeches: response.speech_count,
            entities: response.entity_table.length,
            metrics: response.stylometry.length,
            engine: response.engine,
          },
          elapsed_ms: elapsed,
        },
        {
          timestamp: new Date().toISOString(),
          agent_id: 'gini_chat_analyst',
          task_id: 'screen2-nlp-workbench',
          event_type: 'metric',
          label: 'Bundle ready',
          detail: {
            speech_ids: response.speech_ids.slice(0, 6),
            warnings: response.warnings.length,
          },
          elapsed_ms: elapsed,
        },
      ]);
      setRunStatus('done');
      setLastRunMs(elapsed);
    } catch (reason: unknown) {
      const elapsed = Math.round(performance.now() - startedAt);
      setBundle(null);
      setAnalysisError(
        reason instanceof Error ? reason.message : String(reason));
      setEvents(previous => [
        ...previous,
        {
          timestamp: new Date().toISOString(),
          agent_id: 'gini_chat_analyst',
          task_id: 'screen2-nlp-workbench',
          event_type: 'error',
          label: `${toolName} failed`,
          detail: {
            error: reason instanceof Error ? reason.message : String(reason),
          },
          elapsed_ms: elapsed,
        },
      ]);
      setRunStatus('error');
      setLastRunMs(elapsed);
    } finally {
      setAnalysisLoading(false);
    }
  }, []);

  const analyseSpeechIds = useCallback((speechIds: string[], label: string) => {
    if (!speechIds.length) return;
    setScopeSpeechIds(speechIds);
    setScopeLabel(label);
    void loadBundle(api.inspectSpeechNlp({
      user_id: userId,
      project_id: projectId,
      speech_ids: speechIds,
      top_k: Math.max(8, speechIds.length),
    }), 'inspect_speech_nlp', {
      speech_ids: speechIds.slice(0, 8),
      speech_count: speechIds.length,
    });
  }, [loadBundle, projectId, userId]);

  useEffect(() => {
    if (!target?.speechIds?.length) return;
    setQuery(target.query ?? '');
    setAgentIdsInput((target.agentIds ?? []).join(', '));
    analyseSpeechIds(target.speechIds, target.label);
    // The nonce is the explicit "run this target again" signal from Screen 2.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [targetNonce]);

  async function runAnalysis(): Promise<void> {
    const trimmedQuery = query.trim();
    const ids = agentIds;
    if (ids.length >= 2 && trimmedQuery) {
      setScopeSpeechIds([]);
      setScopeLabel(`Comparison · ${ids.join(' vs ')}`);
      await loadBundle(api.compareSpeakersNlp({
        user_id: userId,
        project_id: projectId,
        agent_ids: ids,
        topic_query: trimmedQuery,
        top_k: 6,
      }), 'compare_speakers_nlp', {
        agent_ids: ids,
        topic_query: trimmedQuery,
      });
      return;
    }
    if (scopeSpeechIds.length) {
      await loadBundle(api.inspectSpeechNlp({
        user_id: userId,
        project_id: projectId,
        speech_ids: scopeSpeechIds,
        top_k: Math.max(8, scopeSpeechIds.length),
      }), 'inspect_speech_nlp', {
        speech_ids: scopeSpeechIds.slice(0, 8),
        speech_count: scopeSpeechIds.length,
      });
      return;
    }
    if (trimmedQuery && ids.length === 1) {
      setScopeLabel(`Topic slice · ${trimmedQuery}`);
      await loadBundle(api.analyzeQuerySliceNlp({
        user_id: userId,
        project_id: projectId,
        agent_id: ids[0],
        query: trimmedQuery,
        top_k: 8,
      }), 'analyze_query_slice_nlp', {
        agent_id: ids[0],
        query: trimmedQuery,
      });
      return;
    }
    if (trimmedQuery) {
      setAnalysisLoading(true);
      setAnalysisError('');
      try {
        const response = await api.searchSpeeches({
          user_id: userId,
          project_id: projectId,
          query: trimmedQuery,
          concepts: [trimmedQuery],
          mode: 'any',
          limit: 12,
        });
        if (!response.ok) {
          throw new Error(response.error || 'Corpus search failed.');
        }
        const hits = (response.results ?? []).slice(0, 10);
        if (!hits.length) {
          throw new Error('No speeches matched that query. Try a broader topic.');
        }
        const speechIds = hits.map((hit: CorpusSearchHit) => hit.speech_id);
        setScopeSpeechIds(speechIds);
        setScopeLabel(`Corpus slice · ${trimmedQuery}`);
        await loadBundle(api.inspectSpeechNlp({
          user_id: userId,
          project_id: projectId,
          speech_ids: speechIds,
          top_k: 12,
        }), 'inspect_speech_nlp', {
          query: trimmedQuery,
          speech_count: speechIds.length,
        });
      } catch (reason: unknown) {
        setBundle(null);
        setAnalysisError(
          reason instanceof Error ? reason.message : String(reason));
        setAnalysisLoading(false);
      }
      return;
    }
    setAnalysisError(
      'Select a speech in Parliament Search, or enter a topic and an agent id.');
  }

  const currentContextMessage = useCallback(() => {
    const parts = ['Use the current Screen-2 working set.'];
    if (scopeSpeechIds.length) {
      parts.push(`${scopeSpeechIds.length} selected speech(es): ${scopeSpeechIds.slice(0, 8).join(', ')}${scopeSpeechIds.length > 8 ? '…' : ''}.`);
    }
    if (agentIds.length) {
      parts.push(`Speaker agent ids: ${agentIds.join(', ')}.`);
    }
    if (query.trim()) {
      parts.push(`Topic query: “${query.trim()}”.`);
    }
    if (bundle) {
      parts.push(`The current analysis bundle contains ${bundle.entity_table.length} entity rows and ${bundle.stylometry.length} stylometry metrics.`);
    }
    return parts.join(' ');
  }, [agentIds, bundle, query, scopeSpeechIds]);

  async function sendChat(
    text: string,
    options: { forceMode?: AgentMode } = {},
  ): Promise<void> {
    const content = text.trim();
    if (!content || isChatBusy || !userId || !projectId) return;
    const mode = options.forceMode ?? agentMode;
    const userMessage: AnalystMessage = {
      id: nextId('user'),
      role: 'user',
      content,
    };
    const assistantId = nextId('assistant');
    const history = messages
      .filter(message => !message.streaming)
      .slice(-8)
      .map(message => ({ role: message.role, content: message.content }));
    setMessages(previous => [
      ...previous,
      userMessage,
      { id: assistantId, role: 'assistant', content: '', streaming: true },
    ]);
    setChatInput('');
    setEvents([]);
    setRunStatus('running');
    setLastRunMs(undefined);
    setIsChatBusy(true);
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const final: AgentStreamFinal = await api.subagentStream(
        content,
        userId,
        projectId,
        history,
        {
          ...(mode === 'analyst' ? { subagent: 'gini_chat_analyst' } : {}),
          active_speeches: scopeSpeechIds,
          active_agent_ids: agentIds,
          deep_thought: deepThought,
        },
        {
          onStart: start => setCellId(start.cell_id),
          onEvent: event => setEvents(previous => [...previous, event]),
        },
        controller.signal,
      );
      setRunStatus(final.ok ? 'done' : 'error');
      setLastRunMs(final.total_duration_ms);
      setMessages(previous => previous.map(message => (
        message.id === assistantId
          ? {
              ...message,
              content: final.reply || final.error || 'The analyst returned no reply.',
              toolCalls: final.tool_calls ?? [],
              error: !final.ok,
              streaming: false,
            }
          : message
      )));
      const usedNlp = (final.tool_calls ?? []).some(call => call.tool.startsWith('inspect_speech_nlp')
        || call.tool.startsWith('analyze_query_slice_nlp')
        || call.tool.startsWith('compare_speakers_nlp'));
      if (usedNlp && !scopeSpeechIds.length && query.trim() && agentIds.length) {
        void runAnalysis();
      }
    } catch (reason: unknown) {
      const aborted = reason instanceof DOMException && reason.name === 'AbortError';
      setRunStatus(aborted ? 'idle' : 'error');
      setMessages(previous => previous.map(message => (
        message.id === assistantId
          ? {
              ...message,
              content: aborted
                ? 'Run stopped. The server checkpoints the turn so it can be resumed.'
                : `Analyst run failed: ${reason instanceof Error ? reason.message : String(reason)}`,
              error: !aborted,
              streaming: false,
            }
          : message
      )));
    } finally {
      abortRef.current = null;
      setIsChatBusy(false);
    }
  }

  function submitChat(event: FormEvent): void {
    event.preventDefault();
    void sendChat(chatInput);
  }

  function quickAction(kind: 'entities' | 'stylometry' | 'inspect' | 'compare'): void {
    const context = currentContextMessage();
    const prompts: Record<typeof kind, string> = {
      entities: `Summarize the entity table. Group people, organisations, laws and numbers, note which speakers use which entities, and flag any overlap worth investigating. ${context}`,
      stylometry: `Explain the stylometry table against each speaker's baseline. Identify the two largest deviations, what they mean rhetorically, and one caveat about sample size. ${context}`,
      inspect: `Inspect the selected speeches. Give me the key people, organisations, legal instruments and numbers, then describe each speaker's register. ${context}`,
      compare: `Compare the selected speakers on this topic. Use the stylometry rows as evidence, identify the sharpest contrast, and cite speech ids for every claim. ${context}`,
    };
    void sendChat(prompts[kind]);
  }

  function stopRun(): void {
    abortRef.current?.abort();
  }

  function exportEntitiesCsv(): void {
    if (!bundle) return;
    const rows: unknown[][] = [
      ['entity', 'label', 'count', 'speakers', 'speech_ids', 'sources'],
      ...bundle.entity_table.map(row => [
        row.text, row.label, row.count,
        row.speakers.join(' | '), row.speech_ids.join(' | '),
        row.sources.join(' | '),
      ]),
    ];
    download('talos-entities.csv', 'text/csv;charset=utf-8', csv(rows));
  }

  function exportStylometryCsv(): void {
    if (!bundle) return;
    const rows: unknown[][] = [
      ['metric', 'label', 'speaker_id', 'display_name', 'value', 'baseline',
        'delta', 'baseline_scope', 'engine'],
      ...bundle.stylometry.flatMap(row => row.values.map(value => [
        row.metric, row.label, value.speaker_id, value.display_name,
        value.value, value.baseline ?? '', value.delta ?? '',
        value.baseline_scope ?? (value.baseline == null ? 'none' : 'persona'),
        row.engine,
      ])),
    ];
    download('talos-stylometry.csv', 'text/csv;charset=utf-8', csv(rows));
  }

  function exportBundleJson(): void {
    if (!bundle) return;
    download(
      'talos-nlp-bundle.json',
      'application/json;charset=utf-8',
      JSON.stringify(bundle, null, 2),
    );
  }

  function clearSelection(): void {
    setScopeSpeechIds([]);
    setScopeLabel('');
    setBundle(null);
    setAnalysisError('');
  }

  const entityCounts = useMemo(() => {
    const counts: Record<NlpEntityLabel, number> = {
      PER: 0, ORG: 0, LOC: 0, LAW: 0, NUM: 0,
    };
    for (const row of bundle?.entity_table ?? []) {
      counts[row.label] += row.count;
    }
    return counts;
  }, [bundle]);

  const speakerCount = useMemo(() => {
    const fromStylometry = countStylometrySpeakers(bundle?.stylometry ?? []);
    if (fromStylometry) return fromStylometry;
    return new Set(
      (bundle?.annotated_speeches ?? []).map(speech => speech.speaker_name),
    ).size;
  }, [bundle]);

  const runDot = runStatus === 'running'
    ? 'bg-amber-400 animate-pulse'
    : runStatus === 'done'
      ? 'bg-emerald-400'
      : runStatus === 'error'
        ? 'bg-red-400'
        : 'bg-slate-600';

  return (
    <section id="analyst-workbench" className="flex min-h-0 flex-col gap-3 animate-fadeIn">
      {/* ── Gini operator drawer (Alt+G) ──────────────────────────────── */}
      <div
        ref={giniRef}
        className="relative flex shrink-0 flex-col overflow-hidden rounded-2xl border border-slate-800 bg-slate-900 shadow-sm"
        style={{
          height: layout.giniExpanded ? `${layout.giniHeight}px` : 40,
          '--gini-height': `${layout.giniHeight}px`,
        } as CSSProperties}
      >
        <div className="flex h-10 shrink-0 items-center gap-2 border-b border-slate-800 bg-gradient-to-r from-slate-900 via-slate-900 to-violet-950/40 px-2.5">
          <button
            type="button"
            onClick={() => setLayout(previous => ({
              ...previous,
              giniExpanded: !previous.giniExpanded,
            }))}
            aria-expanded={layout.giniExpanded}
            aria-controls="gini-operator-body"
            title="Collapse / expand Gini (Alt+G)"
            className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-violet-500/40 bg-violet-500/10 text-violet-200 hover:bg-violet-500/20"
          >
            {layout.giniExpanded ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          </button>
          <span className="flex min-w-0 items-center gap-1.5">
            <Bot className="h-3.5 w-3.5 shrink-0 text-violet-300" />
            <span className="truncate text-[11px] font-semibold text-white">Gini operator</span>
            <span className={`rounded-full border px-1.5 py-0.5 text-[8px] font-mono uppercase ${
              agentMode === 'supervisor'
                ? 'border-amber-500/40 bg-amber-500/10 text-amber-200'
                : 'border-violet-500/40 bg-violet-500/10 text-violet-200'
            }`}>
              {agentMode === 'supervisor' ? 'chat_gini' : 'gini_chat_analyst'}
            </span>
          </span>
          <span className="hidden rounded-full border border-slate-700 bg-slate-950 px-2 py-0.5 text-[9px] font-mono text-slate-400 sm:inline">
            Scope: Workspace
          </span>
          <span className="hidden rounded-full border border-slate-700 bg-slate-950 px-2 py-0.5 text-[9px] font-mono text-slate-400 md:inline">
            Session: Main Session
          </span>
          <button
            type="button"
            onClick={() => setDeepThought(previous => !previous)}
            aria-pressed={deepThought}
            title={deepThought
              ? 'Deep thinking is on (slow System 2) — click to switch Gini to fast replies'
              : 'Deep thinking is off — click to enable slow System 2 reasoning'}
            className={`hidden items-center gap-1 rounded-full border px-2 py-0.5 text-[9px] font-mono sm:inline-flex ${
              deepThought
                ? 'border-violet-500/40 bg-violet-500/10 text-violet-200 hover:bg-violet-500/20'
                : 'border-slate-700 bg-slate-950 text-slate-400 hover:text-slate-200'
            }`}
          >
            <Brain className="h-2.5 w-2.5" />
            {deepThought ? 'Deep thinking' : 'Deep off'}
          </button>
          {bundle && (
            <span className="hidden rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[9px] font-mono text-emerald-200 lg:inline">
              {bundle.speech_count} speeches · {speakerCount} agents
            </span>
          )}
          {!layout.giniExpanded && (
            <button
              type="button"
              onClick={() => {
                setLayout(previous => ({ ...previous, giniExpanded: true }));
                window.setTimeout(() => chatInputRef.current?.focus(), 60);
              }}
              className="min-w-0 flex-1 truncate rounded-lg border border-slate-800 bg-slate-950/70 px-2 py-1 text-left text-[10px] text-slate-500 hover:text-slate-300"
            >
              Ask Gini about the working set…
            </button>
          )}
          <div className="ml-auto flex shrink-0 items-center gap-1.5">
            <span className={`h-1.5 w-1.5 rounded-full ${runDot}`} />
            <span className="hidden font-mono text-[9px] uppercase text-slate-500 sm:inline">
              {runStatus}
            </span>
            {isChatBusy && (
              <button
                type="button"
                onClick={stopRun}
                className="flex items-center gap-1 rounded-md border border-red-500/40 bg-red-500/10 px-1.5 py-1 text-[9px] font-semibold text-red-200 hover:bg-red-500/20"
                title="Stop the analyst at its next safe boundary"
              >
                <Square className="h-2.5 w-2.5" />
                Stop
              </button>
            )}
            <button
              type="button"
              onClick={() => setLayout(previous => ({
                ...previous,
                telemetryOpen: !previous.telemetryOpen,
              }))}
              aria-expanded={layout.telemetryOpen}
              className={`hidden items-center gap-1 rounded-md border px-1.5 py-1 text-[9px] font-mono sm:flex ${
                layout.telemetryOpen
                  ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200'
                  : 'border-slate-700 bg-slate-950 text-slate-400 hover:text-slate-200'
              }`}
              title="Show the live process trace"
            >
              <Activity className="h-3 w-3" />
              {events.length}
            </button>
            <button
              type="button"
              onClick={() => setLayout(previous => ({
                ...previous,
                giniExpanded: !previous.giniExpanded,
              }))}
              className="flex h-7 w-7 items-center justify-center rounded-md border border-slate-700 bg-slate-950 text-slate-400 hover:text-slate-200"
              title={layout.giniExpanded ? 'Collapse Gini' : 'Expand Gini'}
            >
              {layout.giniExpanded ? <Minimize2 className="h-3 w-3" /> : <Maximize2 className="h-3 w-3" />}
            </button>
          </div>
        </div>

        {layout.giniExpanded && (
          <>
            <div id="gini-operator-body" className="flex min-h-0 flex-1">
              <div className="flex min-w-0 flex-1 flex-col">
                <div className="flex-1 space-y-2 overflow-y-auto px-3 py-2 [overscroll-behavior:contain]">
                  {!messages.length && (
                    <div className="rounded-lg border border-dashed border-slate-800 bg-slate-950/50 px-3 py-2 text-[10px] text-slate-500">
                      Ask the analyst about entities, rhetorical register or a speaker contrast.
                      Every turn is grounded in the selected Screen-2 working set.
                    </div>
                  )}
                  {messages.map(message => (
                    <div
                      key={message.id}
                      className={`flex gap-2 ${message.role === 'user' ? 'justify-end' : 'justify-start'}`}
                    >
                      {message.role === 'assistant' && (
                        <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-md border border-violet-500/30 bg-violet-500/10 text-violet-300">
                          <Bot className="h-3 w-3" />
                        </span>
                      )}
                      <div className={`min-w-0 max-w-[86%] rounded-xl border px-2.5 py-1.5 ${
                        message.role === 'user'
                          ? 'border-cyan-500/30 bg-cyan-600/20 text-cyan-50'
                          : message.error
                            ? 'border-red-500/30 bg-red-500/10 text-red-100'
                            : 'border-slate-800 bg-slate-950/80 text-slate-300'
                      }`}>
                        <div className="whitespace-pre-wrap break-words text-[11px] leading-relaxed">
                          {message.role === 'assistant'
                            ? <AnnotatedChatText text={message.content} entities={entities} />
                            : message.content}
                          {message.streaming && (
                            <span className="ml-0.5 inline-block h-3 w-1 animate-pulse bg-violet-300 align-middle" />
                          )}
                        </div>
                        {!!message.toolCalls?.length && (
                          <div className="mt-1 flex flex-wrap gap-1">
                            {message.toolCalls.map((call, index) => (
                              <span
                                key={`${call.tool}-${index}`}
                                title={call.details}
                                className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[8px] ${
                                  call.status === 'done'
                                    ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
                                    : 'border-red-500/30 bg-red-500/10 text-red-200'
                                }`}
                              >
                                <Wrench className="h-2.5 w-2.5" />
                                {call.tool}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                  <div ref={chatEndRef} />
                </div>
                <div className="border-t border-slate-800 bg-slate-950/70 px-2.5 py-2">
                  <div className="mb-1.5 flex flex-wrap gap-1">
                    {([
                      ['inspect', 'Inspect selection'],
                      ['entities', 'Summarise entities'],
                      ['stylometry', 'Explain stylometry'],
                      ['compare', 'Compare speakers'],
                    ] as const).map(([kind, label]) => (
                      <button
                        key={kind}
                        type="button"
                        onClick={() => quickAction(kind)}
                        disabled={isChatBusy}
                        className="rounded-full border border-slate-700 bg-slate-900 px-2 py-0.5 text-[8px] text-slate-300 transition-colors hover:border-violet-500/40 hover:text-violet-200 disabled:opacity-40"
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  <form onSubmit={submitChat} className="flex items-end gap-1.5">
                    <textarea
                      ref={chatInputRef}
                      value={chatInput}
                      onChange={event => setChatInput(event.target.value)}
                      onKeyDown={event => {
                        if (event.key === 'Enter' && !event.shiftKey) {
                          event.preventDefault();
                          void sendChat(chatInput);
                        }
                      }}
                      rows={2}
                      placeholder="Ask about entities, rhetorical register or a speaker contrast…"
                      className="max-h-24 min-h-[34px] flex-1 resize-none rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-[11px] text-white placeholder:text-slate-600 focus:border-violet-500/60 focus:outline-none"
                    />
                    <button
                      type="submit"
                      disabled={isChatBusy || !chatInput.trim()}
                      className="flex h-[34px] w-[34px] shrink-0 items-center justify-center rounded-lg border border-violet-500/50 bg-violet-600 text-white transition-colors hover:bg-violet-500 disabled:opacity-40"
                      title="Send to the analyst"
                    >
                      {isChatBusy
                        ? <Loader2 className="h-4 w-4 animate-spin" />
                        : <Send className="h-4 w-4" />}
                    </button>
                  </form>
                </div>
              </div>

              {layout.telemetryOpen && (
                <div className="hidden w-[280px] shrink-0 flex-col border-l border-slate-800 bg-slate-950/50 lg:flex">
                  <div className="flex shrink-0 items-center justify-between gap-2 border-b border-slate-800 px-2.5 py-1.5">
                    <span className="flex items-center gap-1.5 font-mono text-[9px] uppercase tracking-wide text-slate-500">
                      <Terminal className="h-3 w-3" />
                      Process trace
                    </span>
                    <span className="font-mono text-[9px] text-slate-600">
                      {events.length} · {lastRunMs ? formatMs(lastRunMs) : '—'}
                    </span>
                  </div>
                  <div className="min-h-0 flex-1 overflow-y-auto px-2.5 py-2 [overscroll-behavior:contain]">
                    {!events.length && (
                      <p className="px-1 text-[10px] leading-relaxed text-slate-500">
                        Tool calls, retrieval metrics and warnings arrive here while
                        the analyst works.
                      </p>
                    )}
                    {events.length > 0 && (
                      <ol className="space-y-0">
                        {events.map((event, index) => (
                          <TelemetryRow
                            key={`${event.timestamp}-${index}`}
                            event={event}
                            index={index}
                          />
                        ))}
                      </ol>
                    )}
                  </div>
                  <div className="shrink-0 border-t border-slate-800 p-2">
                    <button
                      type="button"
                      onClick={() => {
                        setAgentMode('supervisor');
                        void sendChat(
                          `Escalation from gini_chat_analyst. ${currentContextMessage()} Investigate this using the supervisor toolset and report the root cause or the next concrete action.`,
                          { forceMode: 'supervisor' },
                        );
                      }}
                      disabled={isChatBusy || !userId || !projectId}
                      className="flex w-full items-center justify-between gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-2 py-1.5 text-[9px] font-medium text-amber-200 hover:bg-amber-500/20 disabled:opacity-40"
                    >
                      <span className="flex items-center gap-1.5">
                        <ArrowUpRight className="h-3 w-3" />
                        Escalate to chat-gini
                      </span>
                      <ChevronRight className="h-3 w-3" />
                    </button>
                  </div>
                </div>
              )}
            </div>
            <div
              role="separator"
              aria-orientation="horizontal"
              aria-label="Resize Gini drawer"
              onPointerDown={beginGiniResize}
              className="group flex h-1.5 shrink-0 cursor-row-resize touch-none items-center justify-center bg-slate-950"
              title="Drag to resize the Gini drawer"
            >
              <GripHorizontal className="h-2 w-4 text-slate-700 group-hover:text-cyan-400" />
            </div>
          </>
        )}
      </div>

      {/* ── Filter & export strip (Alt+F) ─────────────────────────────── */}
      <div className="shrink-0 rounded-2xl border border-slate-800 bg-slate-900/90 shadow-sm">
        <div className="flex flex-wrap items-center gap-1.5 px-2.5 py-1.5">
          <button
            type="button"
            onClick={() => setLayout(previous => ({
              ...previous,
              filterCollapsed: !previous.filterCollapsed,
            }))}
            aria-expanded={!layout.filterCollapsed}
            aria-controls="nlp-controls"
            className="flex items-center gap-1 rounded-md border border-slate-700 bg-slate-950 px-1.5 py-1 text-[9px] font-medium text-slate-300 hover:text-white"
            title="Collapse / expand filters (Alt+F)"
          >
            {layout.filterCollapsed
              ? <ChevronRight className="h-3 w-3" />
              : <ChevronDown className="h-3 w-3" />}
            Filters &amp; export
          </button>
          <span className="rounded-full border border-slate-700 bg-slate-950 px-2 py-0.5 text-[9px] font-mono text-slate-400">
            Scope: {bundle?.scope
              ? bundle.scope.charAt(0).toUpperCase() + bundle.scope.slice(1)
              : '—'}
          </span>
          <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[9px] font-mono text-emerald-200">
            Type: {entityFilter}
          </span>
          <span className="max-w-[180px] truncate rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[9px] font-mono text-cyan-200" title={speakerFilter || 'All speakers'}>
            Speaker: {speakerFilter || 'All'}
          </span>
          {scopeLabel && (
            <span className="max-w-[260px] truncate rounded-full border border-slate-700 bg-slate-950 px-2 py-0.5 font-mono text-[9px] text-slate-500" title={scopeLabel}>
              {scopeLabel}
            </span>
          )}
          {analysisError && (
            <span className="rounded-full border border-red-500/30 bg-red-500/10 px-2 py-0.5 text-[9px] text-red-200">
              {analysisError}
            </span>
          )}
          <div className="ml-auto flex items-center gap-1">
            <button
              type="button"
              onClick={exportBundleJson}
              disabled={!bundle}
              title="Export JSON bundle"
              aria-label="Export JSON bundle"
              className="flex h-7 w-7 items-center justify-center rounded-md border border-slate-700 bg-slate-950 text-slate-400 hover:text-emerald-200 disabled:opacity-30"
            >
              <FileJson className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={exportEntitiesCsv}
              disabled={!bundle}
              title="Export entities CSV"
              aria-label="Export entities CSV"
              className="flex h-7 w-7 items-center justify-center rounded-md border border-slate-700 bg-slate-950 text-slate-400 hover:text-emerald-200 disabled:opacity-30"
            >
              <FileSpreadsheet className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={exportStylometryCsv}
              disabled={!bundle}
              title="Export stylometry CSV"
              aria-label="Export stylometry CSV"
              className="flex h-7 w-7 items-center justify-center rounded-md border border-slate-700 bg-slate-950 text-slate-400 hover:text-emerald-200 disabled:opacity-30"
            >
              <Download className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={resetLayout}
              title="Reset the NLP Lab layout"
              className="flex items-center gap-1 rounded-md border border-slate-700 bg-slate-950 px-1.5 py-1 text-[9px] text-slate-400 hover:text-white"
            >
              <RotateCcw className="h-3 w-3" />
              Reset Layout
            </button>
            <button
              type="button"
              onClick={() => setLayout(previous => ({
                ...previous,
                focusMode: !previous.focusMode,
              }))}
              title="Focus the transcript (Alt+3)"
              className={`flex items-center gap-1 rounded-md border px-1.5 py-1 text-[9px] ${
                layout.focusMode
                  ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200'
                  : 'border-slate-700 bg-slate-950 text-slate-400 hover:text-white'
              }`}
            >
              {layout.focusMode ? <PanelLeftOpen className="h-3 w-3" /> : <PanelLeftClose className="h-3 w-3" />}
              Focus Transcript
            </button>
          </div>
        </div>

        {!layout.filterCollapsed && (
          <div id="nlp-controls" className="grid gap-2 border-t border-slate-800 px-2.5 py-2 md:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)_auto]">
            <label className="relative block">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
              <input
                value={query}
                onChange={event => setQuery(event.target.value)}
                placeholder="Topic or research question, e.g. border security and migration"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 py-1.5 pl-8 pr-2.5 text-[11px] text-white placeholder:text-slate-600 focus:border-cyan-500/60 focus:outline-none"
              />
            </label>
            <label className="relative block">
              <User className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
              <input
                value={agentIdsInput}
                onChange={event => setAgentIdsInput(event.target.value)}
                placeholder="Speaker agent id(s), comma-separated"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 py-1.5 pl-8 pr-2.5 font-mono text-[10px] text-white placeholder:text-slate-600 focus:border-cyan-500/60 focus:outline-none"
              />
            </label>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => void runAnalysis()}
                disabled={analysisLoading}
                className="flex items-center gap-1.5 rounded-lg border border-cyan-500/50 bg-cyan-600 px-2.5 py-1.5 text-[10px] font-semibold text-white hover:bg-cyan-500 disabled:opacity-50"
              >
                {analysisLoading
                  ? <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  : <Zap className="h-3.5 w-3.5" />}
                {analysisLoading ? 'Analysing…' : 'Run NLP analysis'}
              </button>
              {(scopeSpeechIds.length > 0 || bundle) && (
                <button
                  type="button"
                  onClick={clearSelection}
                  className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-[10px] text-slate-400 hover:text-slate-200"
                >
                  <Eraser className="h-3.5 w-3.5" />
                  Clear scope
                </button>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-1 md:col-span-2">
              <span className="mr-1 font-mono text-[9px] uppercase text-slate-500">Type</span>
              {ENTITY_FILTERS.map(item => (
                <button
                  key={item}
                  type="button"
                  onClick={() => setEntityFilter(item)}
                  className={`rounded-full border px-2 py-0.5 font-mono text-[9px] ${
                    entityFilter === item
                      ? 'border-emerald-500/50 bg-emerald-500/15 text-emerald-200'
                      : 'border-slate-800 bg-slate-950 text-slate-500 hover:text-slate-300'
                  }`}
                >
                  {item === 'ALL' ? 'All' : item} {item !== 'ALL' ? entityCounts[item] : ''}
                </button>
              ))}
            </div>
            <label className="flex items-center gap-1.5 text-[9px] text-slate-500 md:col-span-1">
              <span className="shrink-0 font-mono uppercase">Speaker</span>
              <select
                value={speakerFilter}
                onChange={event => setSpeakerFilter(event.target.value)}
                className="min-w-0 flex-1 rounded-lg border border-slate-800 bg-slate-950 px-2 py-1 text-[10px] text-slate-300"
              >
                <option value="">All speakers</option>
                {speakerOptions.map(speaker => (
                  <option key={speaker} value={speaker}>{speaker}</option>
                ))}
              </select>
            </label>
          </div>
        )}
      </div>

      {/* ── Resizable analytical / transcript workspace ─────────────── */}
      <div
        ref={workspaceRef}
        className={`grid min-h-[520px] grid-cols-1 overflow-hidden lg:h-[calc(100dvh-400px)] lg:min-h-[520px] ${
          layout.focusMode
            ? 'lg:grid-cols-[36px_minmax(0,1fr)]'
            : 'lg:grid-cols-[var(--split-left)_6px_minmax(0,1fr)]'
        }`}
        style={{
          '--split-left': `${layout.splitX * 100}%`,
          '--split-x': `${layout.splitX}`,
          '--split-y': `${layout.splitY}`,
        } as CSSProperties}
      >
        {layout.focusMode ? (
          <div className="flex items-center justify-between gap-2 rounded-2xl border border-slate-800 bg-slate-900 p-2 lg:w-9 lg:flex-col lg:justify-start lg:py-3">
            <button
              type="button"
              onClick={() => setLayout(previous => ({ ...previous, focusMode: false }))}
              className="flex h-7 w-7 items-center justify-center rounded-md border border-cyan-500/40 bg-cyan-500/10 text-cyan-200 hover:bg-cyan-500/20"
              title="Restore analytics (Alt+3)"
              aria-label="Restore analytics"
            >
              <PanelLeftOpen className="h-3.5 w-3.5" />
            </button>
            <span className="text-[9px] font-mono uppercase tracking-wide text-slate-500 lg:[writing-mode:vertical-rl]">
              Analytics
            </span>
          </div>
        ) : (
          <div className="flex min-h-[520px] flex-col overflow-hidden rounded-2xl border border-slate-800 bg-slate-900/60 lg:min-h-0">
            {/* Stylometry card (Alt+1) */}
            <section
              className="flex min-h-0 flex-col overflow-hidden bg-slate-900"
              style={{
                height: layout.stylometryCollapsed
                  ? 44
                  : layout.entitiesCollapsed
                    ? 'calc(100% - 44px)'
                    : `${layout.splitY * 100}%`,
              }}
            >
              <header className="flex h-11 shrink-0 items-center gap-2 border-b border-slate-800 bg-gradient-to-r from-slate-900 to-emerald-950/35 px-2.5">
                <button
                  type="button"
                  onClick={() => setLayout(previous => ({
                    ...previous,
                    stylometryCollapsed: !previous.stylometryCollapsed,
                  }))}
                  aria-expanded={!layout.stylometryCollapsed}
                  aria-controls="stylometry-body"
                  className="flex min-w-0 items-center gap-1.5 text-left"
                  title="Collapse / expand Stylometry (Alt+1)"
                >
                  {layout.stylometryCollapsed
                    ? <ChevronRight className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                    : <ChevronDown className="h-3.5 w-3.5 shrink-0 text-slate-400" />}
                  <Gauge className="h-3.5 w-3.5 shrink-0 text-emerald-300" />
                  <span className="truncate text-[11px] font-semibold text-white">Stylometry</span>
                  <span className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 font-mono text-[8px] text-slate-500">
                    {filteredStylometry.length} metrics
                  </span>
                </button>
                <div className="ml-auto flex min-w-0 items-center gap-1 overflow-hidden">
                  {layout.stylometryCollapsed && (
                    topDeltaChips.length ? topDeltaChips.map(chip => (
                      <span key={chip} className="truncate rounded-full border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[8px] text-emerald-200">
                        {chip}
                      </span>
                    )) : (
                      <span className="rounded-full border border-slate-700 bg-slate-950 px-1.5 py-0.5 font-mono text-[8px] text-slate-500">
                        No persona baseline
                      </span>
                    )
                  )}
                  {speakerFilter && (
                    <span className="hidden truncate rounded-full border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[8px] text-cyan-200 sm:inline">
                      {speakerFilter}
                    </span>
                  )}
                </div>
              </header>
              {!layout.stylometryCollapsed && (
                <div id="stylometry-body" className="min-h-0 flex-1 overflow-auto [overscroll-behavior:contain]">
                  {filteredStylometry.length ? (
                    <table className="w-full min-w-[560px] border-separate border-spacing-0 text-left text-[10px]">
                      <thead className="sticky top-0 z-10 bg-slate-950 text-[9px] uppercase tracking-wide text-slate-500">
                        <tr>
                          <th className="sticky left-0 z-20 w-[126px] min-w-[126px] border-b border-slate-800 bg-slate-950 px-2 py-1.5 font-medium">Metric</th>
                          <th className="sticky left-[126px] z-20 w-[110px] min-w-[110px] border-b border-slate-800 bg-slate-950 px-2 py-1.5 font-medium shadow-[2px_0_8px_rgba(0,0,0,0.35)]">Speaker</th>
                          <th className="border-b border-slate-800 px-2 py-1.5 text-right font-medium">Value</th>
                          <th className="border-b border-slate-800 px-2 py-1.5 text-right font-medium">Baseline</th>
                          <th className="border-b border-slate-800 px-2 py-1.5 text-right font-medium">Delta</th>
                        </tr>
                      </thead>
                      <tbody>
                        {filteredStylometry.flatMap(row => row.values.map((value, index) => {
                          const missingBaseline = value.delta == null || value.baseline == null;
                          const deltaTone = missingBaseline
                            ? 'text-slate-500'
                            : Math.abs(value.delta ?? 0) < 0.005
                              ? 'text-slate-400'
                              : (value.delta ?? 0) > 0
                                ? 'text-rose-300'
                                : 'text-emerald-300';
                          return (
                            <tr key={`${row.metric}-${value.speaker_id}`} className="bg-slate-950/40">
                              {index === 0 && (
                                <td rowSpan={row.values.length} className="sticky left-0 z-10 w-[126px] min-w-[126px] border-b border-slate-800/80 bg-slate-900 px-2 py-1.5 align-top">
                                  <div className="truncate text-slate-200" title={row.label}>{row.label}</div>
                                  <div className="font-mono text-[8px] text-slate-500">{row.unit}</div>
                                </td>
                              )}
                              <td className="sticky left-[126px] z-10 w-[110px] min-w-[110px] border-b border-slate-800/80 bg-slate-900 px-2 py-1.5 shadow-[2px_0_8px_rgba(0,0,0,0.35)]">
                                <div className="truncate text-slate-300" title={value.display_name}>
                                  {value.display_name}
                                </div>
                              </td>
                              <td className="border-b border-slate-800/80 px-2 py-1.5 text-right font-mono tabular-nums text-slate-100">
                                {formatNumber(value.value)}
                              </td>
                              <td className="border-b border-slate-800/80 px-2 py-1.5 text-right font-mono tabular-nums text-slate-500">
                                {formatNumber(value.baseline)}
                              </td>
                              <td
                                className={`border-b border-slate-800/80 px-2 py-1.5 text-right font-mono tabular-nums ${deltaTone}`}
                                title={missingBaseline ? MISSING_BASELINE_TOOLTIP : undefined}
                              >
                                {formatDelta(missingBaseline ? null : value.delta)}
                              </td>
                            </tr>
                          );
                        }))}
                      </tbody>
                    </table>
                  ) : (
                    <p className="p-3 text-[10px] text-slate-500">
                      Run an analysis or widen the speaker filter to populate the stylometry matrix.
                    </p>
                  )}
                </div>
              )}
            </section>

            {!layout.stylometryCollapsed && !layout.entitiesCollapsed && (
              <div
                role="separator"
                aria-orientation="horizontal"
                aria-label="Resize Stylometry and Entities panes"
                onPointerDown={beginRowResize}
                onDoubleClick={() => setLayout(previous => ({ ...previous, splitY: DEFAULT_LAYOUT.splitY }))}
                className="group flex h-1.5 shrink-0 cursor-row-resize touch-none items-center justify-center bg-slate-950"
                title="Drag to resize the analytical panes; double-click to reset"
              >
                <GripHorizontal className="h-2 w-4 text-slate-700 group-hover:text-cyan-400" />
              </div>
            )}

            {/* Extracted Entities card (Alt+2) */}
            <section className="flex min-h-0 flex-1 flex-col overflow-hidden bg-slate-900">
              <header className="flex h-11 shrink-0 items-center gap-2 border-b border-slate-800 bg-gradient-to-r from-slate-900 to-cyan-950/30 px-2.5">
                <button
                  type="button"
                  onClick={() => setLayout(previous => ({
                    ...previous,
                    entitiesCollapsed: !previous.entitiesCollapsed,
                  }))}
                  aria-expanded={!layout.entitiesCollapsed}
                  aria-controls="entities-body"
                  className="flex min-w-0 items-center gap-1.5 text-left"
                  title="Collapse / expand Entities (Alt+2)"
                >
                  {layout.entitiesCollapsed
                    ? <ChevronRight className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                    : <ChevronDown className="h-3.5 w-3.5 shrink-0 text-slate-400" />}
                  <Table2 className="h-3.5 w-3.5 shrink-0 text-cyan-300" />
                  <span className="truncate text-[11px] font-semibold text-white">Extracted entities</span>
                  <span className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 font-mono text-[8px] text-slate-500">
                    {filteredEntityRows.length}
                  </span>
                </button>
                <div className="ml-auto flex items-center gap-1 overflow-hidden">
                  {(['PER', 'ORG', 'LOC', 'LAW', 'NUM'] as NlpEntityLabel[]).map(label => (
                    <span key={label} className={`hidden rounded-full border px-1.5 py-0.5 font-mono text-[8px] sm:inline ${ENTITY_TONE[label].badge}`}>
                      {label}: {entityCounts[label]}
                    </span>
                  ))}
                </div>
              </header>
              {!layout.entitiesCollapsed && (
                <div id="entities-body" className="min-h-0 flex-1 overflow-auto [overscroll-behavior:contain]">
                  {filteredEntityRows.length ? (
                    <table className="w-full min-w-[620px] border-separate border-spacing-0 text-left text-[10px]">
                      <thead className="sticky top-0 z-10 bg-slate-950 text-[9px] uppercase tracking-wide text-slate-500">
                        <tr>
                          {([
                            ['entity', 'Entity'],
                            ['label', 'Type'],
                            ['count', 'Count'],
                            ['confidence', 'Confidence'],
                          ] as const).map(([key, label]) => (
                            <th key={key} className="border-b border-slate-800 px-2 py-1.5 font-medium">
                              <button
                                type="button"
                                onClick={() => setEntitySort(key)}
                                className={`inline-flex items-center gap-1 ${entitySort === key ? 'text-slate-200' : 'hover:text-slate-300'}`}
                              >
                                {label}
                                {entitySort === key && <ChevronDown className="h-2.5 w-2.5" />}
                              </button>
                            </th>
                          ))}
                          <th className="border-b border-slate-800 px-2 py-1.5 font-medium">Source</th>
                        </tr>
                      </thead>
                      <tbody>
                        {filteredEntityRows.map(row => {
                          const active = selectedEntity === `${row.label}:${row.text}`;
                          return (
                            <tr
                              key={`${row.label}-${row.text}`}
                              onClick={() => focusEntity(row)}
                              className={`cursor-pointer transition-colors ${
                                active ? 'bg-cyan-500/10' : 'bg-slate-950/40 hover:bg-slate-900'
                              }`}
                            >
                              <td className="max-w-[210px] border-b border-slate-800/80 px-2 py-1.5">
                                <div className="truncate text-slate-200" title={row.text}>{row.text}</div>
                                <div className="truncate text-[8px] text-slate-500" title={row.speakers.join(', ')}>
                                  {row.speakers.join(', ') || '—'}
                                </div>
                              </td>
                              <td className="border-b border-slate-800/80 px-2 py-1.5">
                                <span className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[8px] font-mono ${ENTITY_TONE[row.label].badge}`}>
                                  <span className={`h-1.5 w-1.5 rounded-full ${ENTITY_TONE[row.label].dot}`} />
                                  {row.label}
                                </span>
                              </td>
                              <td className="border-b border-slate-800/80 px-2 py-1.5 text-right font-mono tabular-nums text-slate-400">{row.count}</td>
                              <td className="border-b border-slate-800/80 px-2 py-1.5 text-right font-mono tabular-nums text-slate-500">{entityConfidence(row).toFixed(2)}</td>
                              <td className="border-b border-slate-800/80 px-2 py-1.5 font-mono text-[8px] text-slate-500">{row.sources.join('+') || '—'}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  ) : (
                    <p className="p-3 text-[10px] text-slate-500">
                      No entities match this filter. Select a speech or widen the Type/Speaker filters.
                    </p>
                  )}
                </div>
              )}
            </section>
          </div>
        )}

        {!layout.focusMode && (
          <div
            role="separator"
            aria-orientation="vertical"
            aria-label="Resize analytics and transcript panes"
            onPointerDown={beginColumnResize}
            onDoubleClick={() => setLayout(previous => ({ ...previous, splitX: DEFAULT_LAYOUT.splitX }))}
            className="group hidden cursor-col-resize touch-none items-center justify-center bg-transparent hover:bg-cyan-500/10 lg:flex"
            title="Drag to resize; double-click to restore 55/45"
          >
            <span className="h-10 w-px bg-slate-700 group-hover:w-0.5 group-hover:bg-cyan-400" />
          </div>
        )}

        {/* ── Annotated transcript pane (Alt+3 focus) ───────────────── */}
        <div className="flex min-h-[500px] flex-col overflow-hidden rounded-2xl border border-slate-800 bg-slate-950">
          <div className="flex shrink-0 items-center justify-between gap-2 border-b border-slate-800 bg-slate-900 px-2.5 py-1.5">
            <button
              type="button"
              onClick={() => stepSpeech(-1)}
              disabled={speechList.length < 2 || speechIndex <= 0}
              className="flex items-center gap-1 rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-[9px] text-slate-400 hover:text-white disabled:opacity-30"
            >
              <ChevronLeft className="h-3 w-3" />
              Prev Speech
            </button>
            <div className="min-w-0 text-center">
              <div className="truncate font-mono text-[9px] text-slate-400">
                {speechIndex >= 0 && speechList.length
                  ? `Speech ${speechIndex + 1} of ${speechList.length} · ${activeSpeech?.session_date || 'undated'}`
                  : 'No speech selected'}
              </div>
              <div className="truncate text-[10px] font-medium text-slate-200">
                {activeSpeech?.speaker_name || activeSpeech?.session_title || '—'}
              </div>
            </div>
            <button
              type="button"
              onClick={() => stepSpeech(1)}
              disabled={speechList.length < 2 || speechIndex >= speechList.length - 1}
              className="flex items-center gap-1 rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-[9px] text-slate-400 hover:text-white disabled:opacity-30"
            >
              Next Speech
              <ChevronRight className="h-3 w-3" />
            </button>
          </div>

          {activeSpeech ? (
            <div className="min-h-0 flex-1">
              <AnnotatedTranscript
                speechId={activeSpeech.speech_id}
                text={activeSpeech.text}
                html={activeSpeech.html}
                entities={activeSpeechEntities}
                filter={entityFilter}
                onFilterChange={setEntityFilter}
                fillHeight
              />
            </div>
          ) : (
            <div className="flex min-h-[320px] flex-1 flex-col items-center justify-center p-8 text-center">
              <Tags className="h-8 w-8 text-slate-600" />
              <p className="mt-2 text-xs font-medium text-slate-300">No transcript loaded</p>
              <p className="mt-1 max-w-xs text-[11px] text-slate-500">
                Select a speech in Parliament Search, then use “Analyse”, or run a topic query above.
              </p>
            </div>
          )}

          <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-t border-slate-800 bg-slate-900/80 px-2.5 py-1.5">
            <span className="font-mono text-[9px] text-slate-500">
              {activeSpeech
                ? `${activeSpeech.speech_id} · ${activeSpeech.char_count.toLocaleString('en-GB')} chars · ${bundle?.engine ?? '—'}`
                : 'No active speech'}
            </span>
            <div className="flex items-center gap-1.5">
              {activeSpeech && onUseSpeech && (
                <button
                  type="button"
                  onClick={() => onUseSpeech(
                    activeSpeech.text,
                    `${activeSpeech.speaker_name} · ${activeSpeech.session_date || 'speech'}`,
                  )}
                  className="flex items-center gap-1 rounded-md border border-cyan-500/40 bg-cyan-600/20 px-2 py-1 text-[9px] font-medium text-cyan-100 hover:bg-cyan-600/30"
                >
                  <ArrowUpRight className="h-3 w-3" />
                  Send to Studio
                </button>
              )}
              <span className="inline-flex items-center gap-1 font-mono text-[9px] text-slate-500">
                <Circle className={`h-1.5 w-1.5 ${bundle ? 'fill-emerald-400 text-emerald-400' : 'fill-slate-600 text-slate-600'}`} />
                {bundle ? 'in sync' : 'idle'}
              </span>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
