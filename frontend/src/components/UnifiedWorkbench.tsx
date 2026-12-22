import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from 'react';
import {
  ArrowRight,
  Brain,
  Check,
  ChevronLeft,
  ChevronRight,
  Copy,
  Download,
  ExternalLink,
  FileJson,
  FileSpreadsheet,
  FileText,
  Filter,
  Gauge,
  GripHorizontal,
  Loader2,
  PanelLeftClose,
  PanelLeftOpen,
  RotateCcw,
  Search,
  Table2,
  Tags,
  Upload,
  User,
} from 'lucide-react';

import {
  api,
  type CorpusSearchFilters,
  type NlpEntityLabel,
  type StudioHandoff,
  type WorkbenchRequest,
  type WorkbenchResponse,
  type WorkbenchScope,
  type WorkbenchSnippet,
  type WorkbenchSpeechSummary,
  type WorkbenchTermGroup,
} from '../api';
import AnnotatedTranscript, { type EntityFilter } from './AnnotatedTranscript';
import {
  MISSING_BASELINE_TOOLTIP,
  countStylometrySpeakers,
  formatDelta,
} from './nlpFormat';

const LAYOUT_KEY = 'talos.workbench.layout.v2';
const TEMPLATE_QUERY = 'Gender and Immigration';
const ENTITY_FILTERS: EntityFilter[] = ['ALL', 'PER', 'ORG', 'LOC', 'LAW', 'NUM'];

const ENTITY_TONE: Record<NlpEntityLabel, {
  badge: string;
  dot: string;
}> = {
  PER: { badge: 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200', dot: 'bg-cyan-400' },
  ORG: { badge: 'border-violet-500/40 bg-violet-500/10 text-violet-200', dot: 'bg-violet-400' },
  LOC: { badge: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200', dot: 'bg-emerald-400' },
  LAW: { badge: 'border-amber-500/40 bg-amber-500/10 text-amber-200', dot: 'bg-amber-400' },
  NUM: { badge: 'border-rose-500/40 bg-rose-500/10 text-rose-200', dot: 'bg-rose-400' },
};

const TERM_TONES = [
  { chip: 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200', mark: 'bg-cyan-400/25 text-cyan-100' },
  { chip: 'border-amber-500/40 bg-amber-500/10 text-amber-200', mark: 'bg-amber-300/25 text-amber-100' },
  { chip: 'border-violet-500/40 bg-violet-500/10 text-violet-200', mark: 'bg-violet-400/25 text-violet-100' },
  { chip: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200', mark: 'bg-emerald-400/25 text-emerald-100' },
  { chip: 'border-rose-500/40 bg-rose-500/10 text-rose-200', mark: 'bg-rose-400/25 text-rose-100' },
];

function termTone(label: string, groups: WorkbenchTermGroup[]): number {
  const index = groups.findIndex(group => (
    group.id === label || group.label === label
  ));
  if (index >= 0) return index % TERM_TONES.length;
  let hash = 0;
  for (const char of label) {
    hash = (hash * 31 + char.codePointAt(0)!) >>> 0;
  }
  return hash % TERM_TONES.length;
}

function MatchedPreview({
  text,
  highlights,
  tone,
}: {
  text: string;
  highlights?: Array<{ start: number; end: number }>;
  tone: number;
}) {
  if (!highlights?.length) return <>{text}</>;
  const ranges = highlights
    .filter(range => range.start >= 0 && range.end > range.start)
    .sort((left, right) => left.start - right.start);
  if (!ranges.length) return <>{text}</>;
  const parts: ReactNode[] = [];
  let cursor = 0;
  ranges.forEach((range, index) => {
    const start = Math.min(range.start, text.length);
    const end = Math.min(range.end, text.length);
    if (start > cursor) parts.push(text.slice(cursor, start));
    if (end > start) {
      parts.push(
        <mark
          key={`match-${index}`}
          className={`rounded px-0.5 ${TERM_TONES[tone % TERM_TONES.length].mark}`}
        >
          {text.slice(start, end)}
        </mark>,
      );
    }
    cursor = Math.max(cursor, end);
  });
  if (cursor < text.length) parts.push(text.slice(cursor));
  return <>{parts}</>;
}

interface WorkbenchLayout {
  leftWidth: number;
  resultsHeight: number;
  inspectorSplit: number;
  focusMode: boolean;
  leftCollapsed: boolean;
}

const DEFAULT_LAYOUT: WorkbenchLayout = {
  leftWidth: 0.38,
  resultsHeight: 0.34,
  inspectorSplit: 0.55,
  focusMode: false,
  leftCollapsed: false,
};

function clamp(value: number, low: number, high: number): number {
  return Math.max(low, Math.min(high, value));
}

function loadLayout(): WorkbenchLayout {
  try {
    const parsed = JSON.parse(
      window.localStorage.getItem(LAYOUT_KEY) || '{}',
    ) as Partial<WorkbenchLayout>;
    return {
      ...DEFAULT_LAYOUT,
      ...parsed,
      leftWidth: clamp(Number(parsed.leftWidth) || DEFAULT_LAYOUT.leftWidth, 0.25, 0.7),
      resultsHeight: clamp(Number(parsed.resultsHeight) || DEFAULT_LAYOUT.resultsHeight, 0.2, 0.7),
      inspectorSplit: clamp(Number(parsed.inspectorSplit) || DEFAULT_LAYOUT.inspectorSplit, 0.25, 0.75),
    };
  } catch {
    return { ...DEFAULT_LAYOUT };
  }
}

function formatNumber(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return value.toLocaleString('en-GB', {
    maximumFractionDigits: digits,
    minimumFractionDigits: 0,
  });
}

function formatCitationDate(value: string | undefined): string {
  if (!value) return '';
  const parsed = new Date(`${value}T12:00:00`);
  if (Number.isNaN(parsed.getTime())) return value;
  return parsed.toLocaleDateString('en-GB', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
  });
}

function handoffMetadata(active: WorkbenchResponse['active_speech']): Record<string, string> {
  const metadata: Record<string, string> = {};
  const put = (key: string, value?: string | null) => {
    const cleaned = (value ?? '').trim();
    if (cleaned) metadata[key] = cleaned;
  };
  put('speech_id', active.speech_id);
  put('speaker_id', active.speaker?.id);
  put('display_name', active.speaker?.name);
  put('speaker_role', active.speaker?.role);
  put('speaker_party', active.speaker?.party);
  put('session_id', active.session?.id);
  put('session_title', active.session?.title);
  put('session_date', active.session?.date);
  put('chamber', active.chamber);
  put('source_url', active.source_url || active.session?.url);
  return metadata;
}

function parseAgents(raw: string): string[] {
  return Array.from(new Set(
    raw.split(/[,\s]+/).map(item => item.trim()).filter(Boolean),
  ));
}

interface UnifiedWorkbenchProps {
  userId: string;
  projectId: string;
  onUseInStudio: (handoff: StudioHandoff) => void;
  onOpenIngest: () => void;
  onContextChange?: (context: {
    query: string;
    scope: WorkbenchScope;
    active_speech_id: string;
    selected_agent_ids: string[];
    entity_type_filter: string;
    speech_count: number;
    speaker_count: number;
  }) => void;
}

export default function UnifiedWorkbench({
  userId,
  projectId,
  onUseInStudio,
  onOpenIngest,
  onContextChange,
}: UnifiedWorkbenchProps) {
  const [query, setQuery] = useState(TEMPLATE_QUERY);
  const [scope, setScope] = useState<WorkbenchScope>('hybrid');
  const [matchMode, setMatchMode] = useState<'all' | 'any'>('all');
  const [agentIdsInput, setAgentIdsInput] = useState('');
  const [filters, setFilters] = useState<CorpusSearchFilters>({
    include_presiding: false,
  });
  const [showFilters, setShowFilters] = useState(false);
  const [response, setResponse] = useState<WorkbenchResponse | null>(null);
  const [active, setActive] = useState<WorkbenchResponse['active_speech'] | null>(null);
  const [loading, setLoading] = useState(false);
  const [templateLoading, setTemplateLoading] = useState(true);
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisEnabled, setAnalysisEnabled] = useState(false);
  const [hydrating, setHydrating] = useState(false);
  const [error, setError] = useState('');
  const [entityFilter, setEntityFilter] = useState<EntityFilter>('ALL');
  const [speakerFilter, setSpeakerFilter] = useState('');
  const [citationCopied, setCitationCopied] = useState(false);
  const [odtExporting, setOdtExporting] = useState(false);
  const [layout, setLayout] = useState<WorkbenchLayout>(loadLayout);
  const workspaceRef = useRef<HTMLDivElement | null>(null);
  const leftRef = useRef<HTMLDivElement | null>(null);
  const rafRef = useRef<number | null>(null);
  const pendingRef = useRef<{ key: keyof WorkbenchLayout; value: number } | null>(null);
  const templatePendingRef = useRef(true);

  const agentIds = useMemo(() => parseAgents(agentIdsInput), [agentIdsInput]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      try {
        window.localStorage.setItem(LAYOUT_KEY, JSON.stringify(layout));
      } catch {
        // A blocked storage quota must not break the workbench.
      }
    }, 180);
    return () => window.clearTimeout(timer);
  }, [layout]);

  // Start on the cached template query instead of an empty result pane. If
  // the operator interacts before the cached response arrives, leave their
  // state untouched.
  useEffect(() => {
    let activeRequest = true;
    api.workbenchTemplate()
      .then(result => {
        if (!activeRequest || !templatePendingRef.current) return;
        const template = result.response;
        if (!result.ok || !template?.ok) return;
        setQuery(template.query || result.query || TEMPLATE_QUERY);
        setResponse(template);
        setActive(template.active_speech);
        setAnalysisEnabled(template.analysis_enabled ?? false);
        setSpeakerFilter('');
      })
      .catch(() => {
        // Keep the empty state; the operator can still run Search corpus.
      })
      .finally(() => {
        if (activeRequest) setTemplateLoading(false);
      });
    return () => {
      activeRequest = false;
    };
  }, []);

  useEffect(() => {
    onContextChange?.({
      query,
      scope,
      active_speech_id: active?.speech_id || '',
      selected_agent_ids: agentIds,
      entity_type_filter: entityFilter,
      speech_count: response?.summary_counts.speeches ?? 0,
      speaker_count: response?.summary_counts.speakers ?? 0,
    });
  }, [active?.speech_id, agentIds, entityFilter, onContextChange, query, response, scope]);

  const scheduleLayout = useCallback((key: keyof WorkbenchLayout, value: number) => {
    pendingRef.current = { key, value };
    if (rafRef.current !== null) return;
    rafRef.current = window.requestAnimationFrame(() => {
      rafRef.current = null;
      const pending = pendingRef.current;
      if (!pending) return;
      setLayout(previous => ({ ...previous, [pending.key]: pending.value }));
    });
  }, []);

  const run = useCallback(async (
    activeSpeechId = '',
    options: {
      analyze?: boolean;
      queryOverride?: string;
      analyzeSpeechIds?: string[];
    } = {},
  ) => {
    templatePendingRef.current = false;
    const analyze = options.analyze === true;
    const trimmed = (options.queryOverride ?? query).trim();
    if (!trimmed && scope !== 'agent') {
      setError('Enter a topic query, or choose Agent scope and select an agent.');
      return;
    }
    if (scope === 'agent' && !agentIds.length) {
      setError('Agent scope needs at least one agent id.');
      return;
    }
    if (analyze) {
      setAnalyzing(true);
    } else {
      setLoading(true);
      setAnalysisEnabled(false);
    }
    setError('');
    setHydrating(false);
    try {
      const payload: WorkbenchRequest = {
        user_id: userId,
        project_id: projectId,
        query: trimmed,
        scope,
        mode: matchMode,
        agent_ids: agentIds,
        filters,
        top_k: 8,
        limit: 50,
        analyze,
        ...(activeSpeechId ? { active_speech_id: activeSpeechId } : {}),
        ...(analyze
          ? {
              analyze_speech_ids: options.analyzeSpeechIds
                ?? (activeSpeechId ? [activeSpeechId] : []),
            }
          : {}),
      };
      const next = await api.queryAndAnalyze(payload);
      if (!next.ok) throw new Error(next.error || 'Retrieval failed.');
      setResponse(next);
      setActive(next.active_speech);
      setAnalysisEnabled(next.analysis_enabled ?? analyze);
      setSpeakerFilter('');
    } catch (reason: unknown) {
      if (!analyze) {
        setResponse(null);
        setActive(null);
      }
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      if (analyze) setAnalyzing(false);
      else setLoading(false);
    }
  }, [agentIds, filters, matchMode, projectId, query, scope, userId]);

  const selectSpeech = useCallback(async (row: WorkbenchSpeechSummary) => {
    if (!response) return;
    if (row.speech_id === active?.speech_id && row.has_full_text) return;
    if (analysisEnabled) {
      // The optional NLP pass follows the selected text: re-run retrieval
      // with this speech active and analyze only this record.
      void run(row.speech_id, {
        analyze: true,
        queryOverride: response.query,
        analyzeSpeechIds: [row.speech_id],
      });
      return;
    }
    setHydrating(true);
    setError('');
    try {
      const hydrated = await api.hydrateWorkbenchSpeech({
        user_id: userId,
        project_id: projectId,
        speech_id: row.speech_id,
        query: response.query,
        terms: row.query_terms ?? response.highlight_terms ?? [],
        analyze: analysisEnabled,
        ...(row.agent_id ? { agent_id: row.agent_id } : {}),
      });
      if (!hydrated.ok || !hydrated.active_speech) {
        throw new Error(hydrated.error || 'Could not load the transcript.');
      }
      setActive(hydrated.active_speech);
      setResponse(previous => previous ? {
        ...previous,
        active_speech_id: row.speech_id,
        retrieval: {
          ...previous.retrieval,
          speeches: previous.retrieval.speeches.map(speech => ({
            ...speech,
            has_full_text: speech.speech_id === row.speech_id,
          })),
        },
      } : previous);
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setHydrating(false);
    }
  }, [active?.speech_id, analysisEnabled, projectId, response, run, userId]);

  function resetLayout(): void {
    setLayout({ ...DEFAULT_LAYOUT });
  }

  function beginColumnResize(event: ReactPointerEvent<HTMLDivElement>): void {
    const wrapper = workspaceRef.current;
    if (!wrapper) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    const rect = wrapper.getBoundingClientRect();
    const minLeft = Math.min(0.6, 320 / Math.max(rect.width, 1));
    const move = (moveEvent: PointerEvent) => {
      const ratio = (moveEvent.clientX - rect.left) / Math.max(rect.width, 1);
      scheduleLayout('leftWidth', clamp(ratio, minLeft, 1 - minLeft));
    };
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  }

  function beginResultsResize(event: ReactPointerEvent<HTMLDivElement>): void {
    const left = leftRef.current;
    if (!left) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    const rect = left.getBoundingClientRect();
    const move = (moveEvent: PointerEvent) => {
      const ratio = (moveEvent.clientY - rect.top) / Math.max(rect.height, 1);
      scheduleLayout('resultsHeight', clamp(ratio, 0.18, 0.72));
    };
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  }

  function beginInspectorResize(event: ReactPointerEvent<HTMLDivElement>): void {
    const parent = event.currentTarget.parentElement;
    if (!parent) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    const rect = parent.getBoundingClientRect();
    const move = (moveEvent: PointerEvent) => {
      const ratio = (moveEvent.clientY - rect.top) / Math.max(rect.height, 1);
      scheduleLayout('inspectorSplit', clamp(ratio, 0.25, 0.75));
    };
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  }

  const speakerOptions = useMemo(() => {
    const names = new Set<string>();
    for (const speech of response?.retrieval.speeches ?? []) {
      if (speech.speaker.name) names.add(speech.speaker.name);
    }
    return Array.from(names).sort((left, right) => left.localeCompare(right));
  }, [response]);

  const stylometry = useMemo(() => (
    (response?.stylometry ?? [])
      .map(row => ({
        ...row,
        values: speakerFilter
          ? row.values.filter(cell => cell.display_name === speakerFilter)
          : row.values,
      }))
      .filter(row => row.values.length)
  ), [response, speakerFilter]);

  const entityRows = useMemo(() => {
    const rows = (response?.entity_table ?? []).filter(row => (
      (entityFilter === 'ALL' || row.label === entityFilter)
      && (!speakerFilter || row.speakers.includes(speakerFilter))
    ));
    return [...rows].sort((left, right) => (
      right.count - left.count || left.text.localeCompare(right.text)
    ));
  }, [entityFilter, response, speakerFilter]);

  const activeEntities = useMemo(() => (
    (active?.entities ?? []).filter(entity => (
      entityFilter === 'ALL' || entity.label === entityFilter
    ))
  ), [active, entityFilter]);

  const activeSpeech = useMemo(() => {
    if (!active) return null;
    return {
      speech_id: active.speech_id,
      speaker_id: active.speaker.id || '',
      speaker_name: active.speaker.name || '',
      session_date: active.session.date || '',
      session_title: active.session.title || '',
      text: active.text,
      html: active.html,
      char_count: active.char_count,
    };
  }, [active]);

  const speechIndex = response?.retrieval.speeches.findIndex(
    row => row.speech_id === active?.speech_id) ?? -1;

  function stepSpeech(direction: -1 | 1): void {
    const rows = response?.retrieval.speeches ?? [];
    if (!rows.length) return;
    const current = speechIndex < 0 ? 0 : speechIndex;
    const next = clamp(current + direction, 0, rows.length - 1);
    void selectSpeech(rows[next]);
  }

  function focusEntity(row: { label: string; text: string }): void {
    if (!active) return;
    const span = active.entities.find(entity => (
      entity.label === row.label && entity.text === row.text
    ));
    if (!span) return;
    const mark = document.querySelector<HTMLElement>(
      `#analyst-transcript [data-start="${span.start}"]`,
    );
    if (!mark) return;
    mark.scrollIntoView({ behavior: 'smooth', block: 'center' });
    mark.classList.remove('nlp-entity-flash');
    void mark.offsetWidth;
    mark.classList.add('nlp-entity-flash');
    window.setTimeout(() => mark.classList.remove('nlp-entity-flash'), 900);
  }

  function citationText(): string {
    if (!active) return '';
    return [
      active.speaker.name,
      `Record: ${active.session.title || 'Parliamentary record'}`,
      formatCitationDate(active.session.date),
      active.source_url || active.session.url || '',
    ].filter(Boolean).join(' · ');
  }

  async function copyCitation(): Promise<void> {
    const citation = citationText();
    if (!citation) return;
    try {
      await navigator.clipboard.writeText(citation);
      setCitationCopied(true);
      window.setTimeout(() => setCitationCopied(false), 1600);
    } catch {
      setError('Could not copy the citation to the clipboard.');
    }
  }

  function exportJson(): void {
    if (!response) return;
    download('talos-workbench.json', 'application/json;charset=utf-8',
      JSON.stringify(response, null, 2));
  }

  function exportSpeechText(): void {
    if (!active) return;
    const header = [
      active.speaker.name,
      `Record: ${active.session.title || 'Parliamentary record'}`,
      formatCitationDate(active.session.date),
      active.source_url || active.session.url || '',
    ].filter(Boolean).join('\n');
    const safeId = active.speech_id.replace(/[^A-Za-z0-9._-]+/g, '_');
    download(
      `talos-speech-${safeId}.txt`,
      'text/plain;charset=utf-8',
      `${header}\n\n${active.text}`,
    );
  }

  function exportSpeechMarkdown(): void {
    if (!active) return;
    const citation = citationText();
    const safeId = active.speech_id.replace(/[^A-Za-z0-9._-]+/g, '_');
    download(
      `talos-speech-${safeId}.md`,
      'text/markdown;charset=utf-8',
      [
        `# ${active.speaker.name || 'Speech'}`,
        '',
        citation ? `> ${citation}` : '',
        '',
        active.text,
        '',
      ].join('\n'),
    );
  }

  async function exportSpeechOdt(): Promise<void> {
    if (!active) return;
    const row = response?.retrieval.speeches.find(
      item => item.speech_id === active.speech_id);
    setOdtExporting(true);
    setError('');
    try {
      const blob = await api.exportSpeechOdt({
        user_id: userId,
        project_id: projectId,
        speech_id: active.speech_id,
        query: response?.query || '',
        ...(row?.agent_id ? { agent_id: row.agent_id } : {}),
      });
      const safeId = active.speech_id.replace(/[^A-Za-z0-9._-]+/g, '_');
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = `talos-record-${safeId}.odt`;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (reason: unknown) {
      setError(
        reason instanceof Error
          ? reason.message
          : `ODT export failed: ${String(reason)}`,
      );
    } finally {
      setOdtExporting(false);
    }
  }

  function exportEntitiesCsv(): void {
    if (!response || !analysisEnabled) return;
    const rows: unknown[][] = [
      ['entity', 'label', 'count', 'speakers', 'speech_ids', 'sources'],
      ...response.entity_table.map(row => [
        row.text, row.label, row.count, row.speakers.join(' | '),
        row.speech_ids.join(' | '), row.sources.join(' | '),
      ]),
    ];
    download('talos-entities.csv', 'text/csv;charset=utf-8', csv(rows));
  }

  function exportStylometryCsv(): void {
    if (!response || !analysisEnabled) return;
    const rows: unknown[][] = [
      ['metric', 'label', 'speaker_id', 'display_name', 'value',
        'baseline', 'delta', 'baseline_scope', 'engine'],
      ...response.stylometry.flatMap(row => row.values.map(cell => [
        row.metric, row.label, cell.speaker_id, cell.display_name,
        cell.value, cell.baseline ?? '', cell.delta ?? '',
        cell.baseline_scope ?? (cell.baseline == null ? 'none' : 'persona'),
        row.engine,
      ])),
    ];
    download('talos-stylometry.csv', 'text/csv;charset=utf-8', csv(rows));
  }

  function useInStudio(): void {
    if (!response || !active) return;
    const text = active.text || '';
    if (!text.trim()) return;
    // Hand over the clean, complete active speech only. Retrieval snippets of
    // other speeches are abbreviated match windows (often starting/ending in
    // ellipses); concatenating them into the corpus diluted graph synthesis
    // with residual sentences and ellipsis-separated fragments.
    onUseInStudio({
      kind: 'retrieval_selection',
      label: `${active.speaker.name || 'Speech'} · ${active.session.date || 'undated'}`,
      query: response.query,
      scope: response.scope as WorkbenchScope,
      active_speech_id: active.speech_id,
      agent_ids: agentIds,
      speech_ids: response.retrieval.speeches.map(row => row.speech_id),
      excerpts: [text],
      text,
      metadata: handoffMetadata(active),
      entity_filter: entityFilter,
      generated_at: response.generated_at,
    });
  }

  return (
    <section id="unified-workbench" className="flex h-full min-h-0 flex-col gap-2">
      <div className="shrink-0 rounded-xl border border-slate-800 bg-slate-900/95 px-2 py-1.5 shadow-sm">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="flex items-center gap-1.5 px-1 text-[10px] font-semibold text-white">
            <Brain className="h-3.5 w-3.5 text-cyan-300" />
            Research Workbench
          </span>
          <label className="relative w-full min-w-0 sm:min-w-[220px] sm:flex-1">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
            <input
              value={query}
              onChange={event => {
                templatePendingRef.current = false;
                setQuery(event.target.value);
              }}
              onKeyDown={event => {
                if (event.key === 'Enter') void run();
              }}
              placeholder="Topic, question, or concepts separated by comma/and"
              inputMode="search"
              autoComplete="off"
              enterKeyHint="search"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 py-1.5 pl-8 pr-2.5 text-[11px] text-white placeholder:text-slate-600 focus:border-cyan-500/60 focus:outline-none"
            />
          </label>
          <label className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950 px-1.5 py-1 text-[9px] text-slate-500">
            <span className="font-mono uppercase">Scope</span>
            <select
              value={scope}
              onChange={event => {
                templatePendingRef.current = false;
                setScope(event.target.value as WorkbenchScope);
              }}
              className="bg-transparent text-[10px] text-slate-200 outline-none"
            >
              <option value="hybrid">Hybrid</option>
              <option value="slice">Slice</option>
              <option value="speech">Speech</option>
              <option value="agent">Agent</option>
            </select>
          </label>
          <label
            className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950 px-1.5 py-1 text-[9px] text-slate-500"
            title="All terms requires every concept; Any term is an OR search. Separate concepts with commas or 'and'."
          >
            <span className="font-mono uppercase">Match</span>
            <select
              value={matchMode}
              onChange={event => {
                templatePendingRef.current = false;
                setMatchMode(event.target.value as 'all' | 'any');
              }}
              className="bg-transparent text-[10px] text-slate-200 outline-none"
            >
              <option value="all">All terms</option>
              <option value="any">Any term</option>
            </select>
          </label>
          <label
            className="relative min-w-[180px] flex-1"
            title="Agent ids are shown in the agent panels (Studio tabs, Deliberators, deliberation roster). Paste one or more, comma-separated."
          >
            <User className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
            <input
              value={agentIdsInput}
              onChange={event => {
                templatePendingRef.current = false;
                setAgentIdsInput(event.target.value);
              }}
              placeholder="Agent ids, comma-separated"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 py-1.5 pl-8 pr-2.5 font-mono text-[9px] text-white placeholder:text-slate-600 focus:border-cyan-500/60 focus:outline-none"
            />
          </label>
          <button
            type="button"
            onClick={() => void run()}
            disabled={loading || analyzing}
            className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-cyan-500/50 bg-cyan-600 px-2.5 py-1.5 text-[10px] font-semibold text-white hover:bg-cyan-500 disabled:opacity-50 sm:w-auto"
          >
            {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Search className="h-3.5 w-3.5" />}
            {loading ? 'Retrieving…' : 'Search corpus'}
          </button>
          <button
            type="button"
            onClick={() => void run(active?.speech_id || '', { analyze: true })}
            disabled={!response || analyzing || loading}
            className={`flex items-center gap-1 rounded-lg border px-2 py-1.5 text-[10px] font-medium disabled:opacity-40 ${
              analysisEnabled
                ? 'border-violet-500/50 bg-violet-500/15 text-violet-100 hover:bg-violet-500/25'
                : 'border-violet-500/40 bg-violet-600/10 text-violet-200 hover:bg-violet-600/20'
            }`}
            title="Run the optional NER and stylometry pass on this working set"
          >
            {analyzing
              ? <Loader2 className="h-3.5 w-3.5 animate-spin" />
              : <Brain className="h-3.5 w-3.5" />}
            {analyzing ? 'Analyzing…' : analysisEnabled ? 'Re-analyze' : 'Analyze'}
          </button>
          <button
            type="button"
            onClick={useInStudio}
            disabled={!response || !active}
            className="flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-600/20 px-2 py-1.5 text-[10px] font-medium text-emerald-100 hover:bg-emerald-600/30 disabled:opacity-40"
          >
            Use in Studio <ArrowRight className="h-3 w-3" />
          </button>
          <details className="relative">
            <summary className="flex cursor-pointer list-none items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-[10px] text-slate-300 hover:text-white">
              <Download className="h-3.5 w-3.5" /> Export
            </summary>
            <div className="absolute right-0 z-20 mt-1 w-48 rounded-lg border border-slate-700 bg-slate-900 p-1 shadow-xl">
              <button type="button" onClick={exportSpeechText} disabled={!active} className="flex w-full items-center gap-1.5 rounded px-2 py-1 text-left text-[10px] text-slate-200 hover:bg-slate-800 disabled:opacity-40">
                <FileText className="h-3 w-3" /> Complete speech (.txt)
              </button>
              <button type="button" onClick={exportSpeechMarkdown} disabled={!active} className="flex w-full items-center gap-1.5 rounded px-2 py-1 text-left text-[10px] text-slate-200 hover:bg-slate-800 disabled:opacity-40">
                <FileText className="h-3 w-3" /> Speech + citation (.md)
              </button>
              <button type="button" onClick={() => void exportSpeechOdt()} disabled={!active || odtExporting} className="flex w-full items-center gap-1.5 rounded px-2 py-1 text-left text-[10px] text-slate-200 hover:bg-slate-800 disabled:opacity-40">
                {odtExporting
                  ? <Loader2 className="h-3 w-3 animate-spin" />
                  : <FileText className="h-3 w-3" />}
                Complete record (.odt)
              </button>
              <div className="my-1 border-t border-slate-800" />
              <button type="button" onClick={exportJson} className="flex w-full items-center gap-1.5 rounded px-2 py-1 text-left text-[10px] text-slate-300 hover:bg-slate-800">
                <FileJson className="h-3 w-3" /> JSON bundle
              </button>
              <button type="button" onClick={exportEntitiesCsv} disabled={!analysisEnabled} className="flex w-full items-center gap-1.5 rounded px-2 py-1 text-left text-[10px] text-slate-300 hover:bg-slate-800 disabled:opacity-40">
                <FileSpreadsheet className="h-3 w-3" /> Entities CSV
              </button>
              <button type="button" onClick={exportStylometryCsv} disabled={!analysisEnabled} className="flex w-full items-center gap-1.5 rounded px-2 py-1 text-left text-[10px] text-slate-300 hover:bg-slate-800 disabled:opacity-40">
                <FileSpreadsheet className="h-3 w-3" /> Stylometry CSV
              </button>
            </div>
          </details>
          <button
            type="button"
            onClick={onOpenIngest}
            className="flex items-center gap-1 rounded-lg border border-amber-500/40 bg-amber-500/10 px-2 py-1.5 text-[10px] text-amber-200 hover:bg-amber-500/20"
          >
            <Upload className="h-3.5 w-3.5" /> Ingest
          </button>
          <button
            type="button"
            onClick={() => setShowFilters(value => !value)}
            aria-expanded={showFilters}
            className={`flex items-center gap-1 rounded-lg border px-2 py-1.5 text-[10px] ${showFilters ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200' : 'border-slate-700 bg-slate-950 text-slate-400'}`}
          >
            <Filter className="h-3.5 w-3.5" /> Filters
          </button>
          <button type="button" onClick={resetLayout} title="Reset layout" className="flex h-7 w-7 items-center justify-center rounded-md border border-slate-700 bg-slate-950 text-slate-400 hover:text-white">
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setLayout(previous => ({ ...previous, focusMode: !previous.focusMode }))}
            className={`flex items-center gap-1 rounded-md border px-2 py-1.5 text-[9px] ${layout.focusMode ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200' : 'border-slate-700 bg-slate-950 text-slate-400'}`}
          >
            {layout.focusMode ? <PanelLeftOpen className="h-3 w-3" /> : <PanelLeftClose className="h-3 w-3" />}
            Focus
          </button>
        </div>
        {!!response?.query_breakdown?.length && (
          <div className="mt-1 flex flex-wrap items-center gap-1 border-t border-slate-800 pt-1 text-[9px]">
            <span className="px-1 font-mono uppercase tracking-wide text-slate-500">
              Query terms
            </span>
            {response.query_breakdown.map((group, index) => (
              <span
                key={`${group.id}-${index}`}
                className={`inline-flex max-w-full items-center gap-1 rounded-full border px-1.5 py-0.5 ${TERM_TONES[index % TERM_TONES.length].chip}`}
                title={group.terms.join(', ')}
              >
                <span className="shrink-0 font-semibold">{group.label}</span>
                {group.count !== undefined && (
                  <span className="shrink-0 font-mono opacity-60">
                    {group.count}
                  </span>
                )}
                {!!group.terms.length && (
                  <span className="truncate opacity-75">
                    {group.terms.slice(0, 6).join(' · ')}
                  </span>
                )}
              </span>
            ))}
          </div>
        )}
        {showFilters && (
          <div className="mt-1.5 grid gap-1.5 border-t border-slate-800 pt-1.5 sm:grid-cols-2 lg:grid-cols-6">
            <input type="date" value={filters.date_from ?? ''} onChange={event => setFilters(prev => ({ ...prev, date_from: event.target.value || undefined }))} className="rounded border border-slate-800 bg-slate-950 px-2 py-1 text-[10px] text-white" aria-label="From date" />
            <input type="date" value={filters.date_to ?? ''} onChange={event => setFilters(prev => ({ ...prev, date_to: event.target.value || undefined }))} className="rounded border border-slate-800 bg-slate-950 px-2 py-1 text-[10px] text-white" aria-label="To date" />
            <input value={filters.speaker_id ?? ''} onChange={event => setFilters(prev => ({ ...prev, speaker_id: event.target.value || undefined }))} placeholder="Speaker id/name" className="rounded border border-slate-800 bg-slate-950 px-2 py-1 text-[10px] text-white" />
            <input value={filters.chamber ?? ''} onChange={event => setFilters(prev => ({ ...prev, chamber: event.target.value || undefined }))} placeholder="Chamber" className="rounded border border-slate-800 bg-slate-950 px-2 py-1 text-[10px] text-white" />
            <input value={filters.party ?? ''} onChange={event => setFilters(prev => ({ ...prev, party: event.target.value || undefined }))} placeholder="Party id" className="rounded border border-slate-800 bg-slate-950 px-2 py-1 text-[10px] text-white" />
            <label className="flex items-center gap-1 text-[9px] text-slate-400">
              <input type="checkbox" checked={Boolean(filters.include_presiding)} onChange={event => setFilters(prev => ({ ...prev, include_presiding: event.target.checked }))} className="accent-cyan-500" />
              Include presiding
            </label>
          </div>
        )}
        {error && <p className="mt-1.5 rounded border border-red-500/30 bg-red-500/10 px-2 py-1 text-[10px] text-red-200">{error}</p>}
      </div>

      <div
        ref={workspaceRef}
        className={`grid min-h-0 flex-1 grid-cols-1 overflow-hidden ${
          layout.focusMode
            ? 'lg:grid-cols-[36px_minmax(0,1fr)]'
            : 'lg:grid-cols-[var(--wb-left)_6px_minmax(0,1fr)]'
        }`}
        style={{ '--wb-left': `${layout.leftWidth * 100}%` } as CSSProperties}
      >
        {layout.focusMode ? (
          <div className="flex items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900 p-2 lg:w-9 lg:flex-col lg:py-3">
            <button type="button" onClick={() => setLayout(prev => ({ ...prev, focusMode: false }))} className="flex h-7 w-7 items-center justify-center rounded-md border border-cyan-500/40 bg-cyan-500/10 text-cyan-200" title="Restore analytics">
              <PanelLeftOpen className="h-3.5 w-3.5" />
            </button>
            <span className="text-[9px] font-mono uppercase text-slate-500 lg:[writing-mode:vertical-rl]">Analytics</span>
          </div>
        ) : (
          <div ref={leftRef} className="flex min-h-[520px] flex-col overflow-hidden rounded-xl border border-slate-800 bg-slate-900/60 lg:min-h-0">
            <section
              className={`flex min-h-0 flex-col overflow-hidden ${analysisEnabled ? '' : 'flex-1'}`}
              style={analysisEnabled ? { height: `${layout.resultsHeight * 100}%` } : undefined}
            >
              <header className="flex h-9 shrink-0 items-center gap-2 border-b border-slate-800 px-2.5">
                <Search className="h-3.5 w-3.5 text-cyan-300" />
                <span className="text-[10px] font-semibold text-white">Retrieved speeches</span>
                <span className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 font-mono text-[8px] text-slate-500">
                  {response?.retrieval.total ?? 0}
                </span>
                <span className="ml-auto font-mono text-[8px] text-slate-500">
                  {response?.retrieval.source || '—'}
                </span>
              </header>
              <div className="min-h-0 flex-1 overflow-y-auto [overscroll-behavior:contain]">
                {loading && <div className="p-3 text-[10px] text-slate-500"><Loader2 className="mr-1 inline h-3 w-3 animate-spin" /> Retrieving…</div>}
                {!loading && !response && templateLoading && (
                  <div className="p-3 text-[10px] text-slate-500">
                    <Loader2 className="mr-1 inline h-3 w-3 animate-spin" /> Loading template query…
                  </div>
                )}
                {!loading && !response && !templateLoading && <p className="p-3 text-[10px] text-slate-500">Run Search corpus to populate the result list.</p>}
                {(response?.retrieval.speeches ?? []).map(row => (
                  <button
                    key={row.speech_id}
                    type="button"
                    onClick={() => void selectSpeech(row)}
                    className={`w-full border-b border-slate-800/80 px-2.5 py-2 text-left transition-colors ${row.speech_id === active?.speech_id ? 'bg-cyan-500/10' : 'hover:bg-slate-950/60'}`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="truncate text-[10px] font-semibold text-slate-200">{row.speaker.name}</div>
                        <div className="mt-0.5 flex flex-wrap items-center gap-1 text-[8px] text-slate-500">
                          <span>{row.session.date || 'undated'}</span>
                          <span>·</span>
                          <span className="truncate">{row.chamber}</span>
                        </div>
                      </div>
                      <span className="shrink-0 font-mono text-[8px] text-slate-600">{row.sources.join('+')}</span>
                    </div>
                    {(() => {
                      const previews: WorkbenchSnippet[] = row.snippets?.length
                        ? row.snippets.slice(0, 2)
                        : [{
                            concept: row.snippet_concept,
                            text: row.snippet,
                            highlights: row.highlights,
                          }];
                      return (
                        <div className="mt-1 space-y-1">
                          {previews.map((preview, index) => {
                            const tone = termTone(
                              preview.concept || '',
                              response?.query_breakdown ?? [],
                            );
                            return (
                              <div
                                key={`${preview.concept || 'match'}-${index}`}
                                className="flex items-start gap-1"
                              >
                                {preview.concept && (
                                  <span className={`mt-0.5 shrink-0 rounded border px-1 py-0.5 font-mono text-[7px] ${TERM_TONES[tone].chip}`}>
                                    {preview.concept}
                                  </span>
                                )}
                                <p className="line-clamp-2 text-[9px] leading-relaxed text-slate-500">
                                  <MatchedPreview
                                    text={preview.text}
                                    highlights={preview.highlights}
                                    tone={tone}
                                  />
                                </p>
                              </div>
                            );
                          })}
                        </div>
                      );
                    })()}
                    {analysisEnabled && (
                      <div className="mt-1 flex flex-wrap gap-1">
                        {(Object.entries(row.entity_counts) as Array<[NlpEntityLabel, number]>).slice(0, 5).map(([label, count]) => (
                          <span key={label} className={`rounded border px-1 py-0.5 font-mono text-[7px] ${ENTITY_TONE[label].badge}`}>{label}:{count}</span>
                        ))}
                      </div>
                    )}
                  </button>
                ))}
              </div>
            </section>
            {analysisEnabled ? (
              <>
            <div onPointerDown={beginResultsResize} onDoubleClick={() => scheduleLayout('resultsHeight', DEFAULT_LAYOUT.resultsHeight)} className="group flex h-1.5 shrink-0 cursor-row-resize items-center justify-center bg-slate-950" title="Drag to resize the result list">
              <GripHorizontal className="h-2 w-4 text-slate-700 group-hover:text-cyan-400" />
            </div>
            <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
              <section className="flex min-h-0 flex-col overflow-hidden" style={{ height: `${layout.inspectorSplit * 100}%` }}>
                <header className="flex h-9 shrink-0 items-center gap-2 border-b border-slate-800 px-2.5">
                  <Gauge className="h-3.5 w-3.5 text-emerald-300" />
                  <span className="text-[10px] font-semibold text-white">Stylometry</span>
                  <span className="font-mono text-[8px] text-slate-500">{stylometry.length} metrics</span>
                  <select value={speakerFilter} onChange={event => setSpeakerFilter(event.target.value)} className="ml-auto max-w-[130px] rounded border border-slate-800 bg-slate-950 px-1.5 py-0.5 text-[9px] text-slate-300">
                    <option value="">All speakers</option>
                    {speakerOptions.map(name => <option key={name} value={name}>{name}</option>)}
                  </select>
                </header>
                <div className="min-h-0 flex-1 overflow-auto [overscroll-behavior:contain]">
                  {stylometry.length ? (
                    <table className="w-full min-w-[540px] border-separate border-spacing-0 text-left text-[9px]">
                      <thead className="sticky top-0 z-10 bg-slate-950 text-[8px] uppercase text-slate-500">
                        <tr>
                          <th className="sticky left-0 z-20 w-[120px] border-b border-slate-800 bg-slate-950 px-2 py-1.5">Metric</th>
                          <th className="sticky left-[120px] z-20 w-[105px] border-b border-slate-800 bg-slate-950 px-2 py-1.5 shadow-[2px_0_8px_rgba(0,0,0,0.35)]">Speaker</th>
                          <th className="border-b border-slate-800 px-2 py-1.5 text-right">Value</th>
                          <th className="border-b border-slate-800 px-2 py-1.5 text-right">Baseline</th>
                          <th className="border-b border-slate-800 px-2 py-1.5 text-right">Delta</th>
                        </tr>
                      </thead>
                      <tbody>
                        {stylometry.flatMap(row => row.values.map((cell, index) => {
                          const missing = cell.delta == null || cell.baseline == null;
                          return (
                            <tr key={`${row.metric}-${cell.speaker_id}`}>
                              {index === 0 && (
                                <td rowSpan={row.values.length} className="sticky left-0 z-10 w-[120px] border-b border-slate-800/80 bg-slate-900 px-2 py-1 align-top text-slate-300">{row.label}</td>
                              )}
                              <td className="sticky left-[120px] z-10 w-[105px] truncate border-b border-slate-800/80 bg-slate-900 px-2 py-1 text-slate-400">{cell.display_name}</td>
                              <td className="border-b border-slate-800/80 px-2 py-1 text-right font-mono text-slate-200">{formatNumber(cell.value)}</td>
                              <td className="border-b border-slate-800/80 px-2 py-1 text-right font-mono text-slate-500">{formatNumber(cell.baseline)}</td>
                              <td className={`border-b border-slate-800/80 px-2 py-1 text-right font-mono ${missing ? 'text-slate-500' : 'text-slate-300'}`} title={missing ? MISSING_BASELINE_TOOLTIP : undefined}>{formatDelta(missing ? null : cell.delta)}</td>
                            </tr>
                          );
                        }))}
                      </tbody>
                    </table>
                  ) : <p className="p-3 text-[10px] text-slate-500">No stylometry yet.</p>}
                </div>
              </section>
              <div onPointerDown={beginInspectorResize} onDoubleClick={() => scheduleLayout('inspectorSplit', DEFAULT_LAYOUT.inspectorSplit)} className="group flex h-1.5 shrink-0 cursor-row-resize items-center justify-center bg-slate-950" title="Drag to resize the inspector">
                <GripHorizontal className="h-2 w-4 text-slate-700 group-hover:text-cyan-400" />
              </div>
              <section className="flex min-h-0 flex-1 flex-col overflow-hidden">
                <header className="flex h-9 shrink-0 items-center gap-2 border-b border-slate-800 px-2.5">
                  <Table2 className="h-3.5 w-3.5 text-cyan-300" />
                  <span className="text-[10px] font-semibold text-white">Extracted entities</span>
                  <span className="font-mono text-[8px] text-slate-500">{entityRows.length}</span>
                </header>
                <div className="min-h-0 flex-1 overflow-auto [overscroll-behavior:contain]">
                  {entityRows.length ? (
                    <table className="w-full min-w-[520px] border-separate border-spacing-0 text-left text-[9px]">
                      <thead className="sticky top-0 z-10 bg-slate-950 text-[8px] uppercase text-slate-500">
                        <tr>
                          <th className="border-b border-slate-800 px-2 py-1.5">Entity</th>
                          <th className="border-b border-slate-800 px-2 py-1.5">Type</th>
                          <th className="border-b border-slate-800 px-2 py-1.5 text-right">Count</th>
                          <th className="border-b border-slate-800 px-2 py-1.5">Source</th>
                        </tr>
                      </thead>
                      <tbody>
                        {entityRows.map(row => (
                          <tr key={`${row.label}-${row.text}`} onClick={() => focusEntity(row)} className="cursor-pointer bg-slate-950/40 hover:bg-slate-900">
                            <td className="max-w-[180px] truncate border-b border-slate-800/80 px-2 py-1 text-slate-200" title={row.text}>{row.text}</td>
                            <td className="border-b border-slate-800/80 px-2 py-1"><span className={`rounded border px-1 py-0.5 font-mono text-[7px] ${ENTITY_TONE[row.label].badge}`}>{row.label}</span></td>
                            <td className="border-b border-slate-800/80 px-2 py-1 text-right font-mono text-slate-400">{row.count}</td>
                            <td className="border-b border-slate-800/80 px-2 py-1 font-mono text-[7px] text-slate-500">{row.sources.join('+')}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  ) : <p className="p-3 text-[10px] text-slate-500">No entities match this filter.</p>}
                </div>
              </section>
            </div>
              </>
            ) : (
              <div className="flex h-10 shrink-0 items-center justify-between gap-2 border-t border-slate-800 bg-slate-950/80 px-2.5">
                <span className="font-mono text-[9px] text-slate-500">
                  NER / stylometry is optional and currently off.
                </span>
                <button
                  type="button"
                  onClick={() => void run(active?.speech_id || '', { analyze: true })}
                  disabled={!response || analyzing}
                  className="flex items-center gap-1 rounded-md border border-violet-500/40 bg-violet-500/10 px-2 py-1 text-[9px] font-medium text-violet-200 hover:bg-violet-500/20 disabled:opacity-40"
                >
                  {analyzing
                    ? <Loader2 className="h-3 w-3 animate-spin" />
                    : <Brain className="h-3 w-3" />}
                  {analyzing ? 'Analyzing…' : 'Analyze working set'}
                </button>
              </div>
            )}
          </div>
        )}

        {!layout.focusMode && (
          <div onPointerDown={beginColumnResize} onDoubleClick={() => scheduleLayout('leftWidth', DEFAULT_LAYOUT.leftWidth)} className="group hidden cursor-col-resize touch-none items-center justify-center bg-transparent hover:bg-cyan-500/10 lg:flex" title="Drag to resize; double-click to restore 38/62">
            <span className="h-10 w-px bg-slate-700 group-hover:w-0.5 group-hover:bg-cyan-400" />
          </div>
        )}

        <div className="flex min-h-[500px] flex-col overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
          <div className="flex shrink-0 items-center justify-between gap-2 border-b border-slate-800 bg-slate-900 px-2.5 py-1.5">
            <div className="flex shrink-0 items-center gap-1">
              <button type="button" onClick={() => stepSpeech(-1)} disabled={speechIndex <= 0} className="flex items-center gap-1 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-[9px] text-slate-400 disabled:opacity-30">
                <ChevronLeft className="h-3 w-3" /> Prev
              </button>
              <button type="button" onClick={() => stepSpeech(1)} disabled={speechIndex < 0 || speechIndex >= (response?.retrieval.speeches.length ?? 0) - 1} className="flex items-center gap-1 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-[9px] text-slate-400 disabled:opacity-30">
                Next <ChevronRight className="h-3 w-3" />
              </button>
            </div>
            <div className="min-w-0 flex-1 text-center">
              <div className="truncate font-mono text-[9px] text-slate-400">
                {speechIndex >= 0
                  ? `Speech ${speechIndex + 1} of ${response?.retrieval.speeches.length ?? 0} · ${active?.session.date || 'undated'}`
                  : 'No speech selected'}
              </div>
              <div className="truncate text-[10px] font-medium text-slate-200">{active?.speaker.name || '—'}</div>
            </div>
            <div className="flex shrink-0 items-center gap-1">
              <button
                type="button"
                onClick={() => void copyCitation()}
                disabled={!active}
                className="flex items-center gap-1 rounded border border-cyan-500/40 bg-cyan-500/10 px-2 py-1 text-[9px] font-semibold text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-40"
                title="Copy citation with the complete deliberation record name"
              >
                {citationCopied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
                {citationCopied ? 'Copied' : 'Cite'}
              </button>
              {(active?.source_url || active?.session.url) && (
                <a
                  href={active.source_url || active.session.url}
                  target="_blank"
                  rel="noreferrer"
                  className="flex items-center gap-1 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-[9px] font-semibold text-slate-300 hover:text-white"
                  title="Open the complete parliamentary record source"
                >
                  <ExternalLink className="h-3 w-3" />
                  Source
                </a>
              )}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-1 border-b border-slate-800/70 px-2 py-1">
            {analysisEnabled ? (
              <>
                <span className="mr-1 font-mono text-[8px] uppercase text-slate-500">Type</span>
                {ENTITY_FILTERS.map(label => (
                  <button key={label} type="button" onClick={() => setEntityFilter(label)} className={`rounded-full border px-1.5 py-0.5 font-mono text-[8px] ${entityFilter === label ? 'border-emerald-500/50 bg-emerald-500/15 text-emerald-200' : 'border-slate-800 bg-slate-950 text-slate-500'}`}>{label === 'ALL' ? 'All' : label}</button>
                ))}
              </>
            ) : (
              <span className="rounded-full border border-slate-800 bg-slate-950 px-1.5 py-0.5 font-mono text-[8px] text-slate-500">
                Retrieval highlights only
              </span>
            )}
            {hydrating && <span className="ml-auto flex items-center gap-1 text-[9px] text-cyan-300"><Loader2 className="h-3 w-3 animate-spin" /> Loading transcript…</span>}
            {active?.query_highlights?.length ? <span className={`${hydrating ? '' : 'ml-auto'} rounded border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[8px] text-amber-200`}>{active.query_highlights.length} matched terms</span> : null}
          </div>
          {activeSpeech ? (
            <div className="min-h-0 flex-1">
              <AnnotatedTranscript
                speechId={activeSpeech.speech_id}
                text={activeSpeech.text}
                html={activeSpeech.html}
                entities={activeEntities}
                filter={entityFilter}
                onFilterChange={setEntityFilter}
                fillHeight
              />
            </div>
          ) : (
            <div className="flex flex-1 flex-col items-center justify-center p-6 text-center">
              <Tags className="h-7 w-7 text-slate-600" />
              <p className="mt-2 text-[11px] text-slate-300">{templateLoading ? 'Loading template query' : 'No transcript loaded'}</p>
              <p className="mt-1 text-[10px] text-slate-500">{templateLoading ? `${TEMPLATE_QUERY} is loading from the cache.` : 'Run a retrieval to populate the reader.'}</p>
            </div>
          )}
          <div className="shrink-0 border-t border-slate-800 bg-slate-900/70 px-2.5 py-1 font-mono text-[8px] text-slate-500">
            {active ? `${active.speech_id} · ${active.char_count.toLocaleString('en-GB')} chars · ${response?.engine || '—'}` : '—'}
          </div>
        </div>
      </div>
    </section>
  );
}

function csv(rows: unknown[][]): string {
  return rows.map(row => row.map(value => {
    const text = String(value ?? '');
    return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  }).join(',')).join('\n');
}

function download(name: string, mime: string, content: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = name;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
