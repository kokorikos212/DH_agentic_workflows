import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Archive,
  ChevronRight,
  Download,
  HardDrive,
  Loader2,
  Plus,
  RefreshCw,
  Search,
  Server,
  Trash2,
  X,
} from 'lucide-react';

import {
  api,
  type TelemetryEventRecord,
  type TelemetryRetentionStatus,
  type TelemetryRunSummary,
} from '../api';
import {
  SESSION_ENDED_EVENT,
  STATIC_DEMO,
  downloadWithAuth,
  hasActiveSession,
} from '../apiConfig';

const SUBSYSTEM_TABS: Array<{ id: string; label: string }> = [
  { id: 'all', label: 'All' },
  { id: 'pipeline', label: 'Pipeline' },
  { id: 'agent_turns', label: 'Agent & Tools' },
  { id: 'rag_nlp', label: 'RAG & NLP' },
  { id: 'experiments', label: 'Experiments' },
  { id: 'research_notes', label: 'Research Notes' },
];

const LEVEL_CLASS: Record<string, string> = {
  error: 'text-red-300',
  critical: 'text-red-300',
  warn: 'text-amber-300',
  warning: 'text-amber-300',
  info: 'text-slate-300',
  debug: 'text-slate-500',
};

function formatBytes(value: number): string {
  if (value >= 1024 * 1024) return `${(value / (1024 * 1024)).toFixed(2)} MB`;
  if (value >= 1024) return `${(value / 1024).toFixed(1)} KB`;
  return `${value} B`;
}

function formatAge(days: number): string {
  if (days >= 1) return `${days.toFixed(1)} d`;
  const hours = Math.max(0, days * 24);
  return hours >= 1 ? `${hours.toFixed(1)} h` : '< 1 h';
}

function compactJson(value: unknown, limit = 420): string {
  let text = '';
  try {
    text = JSON.stringify(value ?? {});
  } catch {
    text = String(value);
  }
  return text.length > limit ? `${text.slice(0, limit)}…` : text;
}

/** The local-first Telemetry Dock workbench.
 *
 * Everything it reads or writes lives under `TALOS_LOGS_DIR`; it never
 * reaches an external service. The parent renders it only while the dock is
 * open, so the polling interval runs only in that window.
 */
export default function TelemetryWorkbench() {
  const [runs, setRuns] = useState<TelemetryRunSummary[]>([]);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [retention, setRetention] = useState<TelemetryRetentionStatus | null>(null);
  const [runId, setRunId] = useState<string>('active');
  const [subsystem, setSubsystem] = useState<string>('all');
  const [query, setQuery] = useState<string>('');
  const [appliedQuery, setAppliedQuery] = useState<string>('');
  const [events, setEvents] = useState<TelemetryEventRecord[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string>('');
  const [note, setNote] = useState<string>('');
  const [tags, setTags] = useState<string>('');
  const [busy, setBusy] = useState<string>('');
  const [notice, setNotice] = useState<string>('');
  const [alertDismissed, setAlertDismissed] = useState<boolean>(false);
  const abortRef = useRef<AbortController | null>(null);

  const load = useCallback(async (showSpinner = true) => {
    if (STATIC_DEMO) {
      setLoading(false);
      setError('The telemetry workbench needs the Talos server; this is the static preview.');
      return;
    }
    if (!hasActiveSession()) {
      abortRef.current?.abort();
      abortRef.current = null;
      setLoading(false);
      return;
    }
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    if (showSpinner) setLoading(true);
    try {
      const listing = await api.telemetryRuns(controller.signal);
      if (controller.signal.aborted) return;
      if (!listing.ok) throw new Error(listing.error || 'Could not list telemetry runs.');
      setRuns(listing.runs || []);
      setActiveRunId(listing.active_run_id ?? null);
      setRetention(listing.retention ?? null);
      if (runId !== 'active'
          && !(listing.runs || []).some(run => run.run_id === runId)) {
        setRunId('active');
      }
      const feed = await api.telemetryEvents(
        runId, subsystem, 200, appliedQuery, controller.signal);
      if (controller.signal.aborted) return;
      if (!feed.ok) throw new Error(feed.error || 'Could not read telemetry events.');
      setEvents(feed.events || []);
      setError('');
    } catch (err) {
      if (controller.signal.aborted) return;
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
      if (!controller.signal.aborted) setLoading(false);
    }
  }, [runId, subsystem, appliedQuery]);

  useEffect(() => {
    if (!hasActiveSession()) {
      setLoading(false);
      return;
    }
    void load();
  }, [load]);

  useEffect(() => {
    if (!hasActiveSession()) return;
    const handle = window.setInterval(() => {
      if (hasActiveSession()) void load(false);
    }, 5000);
    return () => window.clearInterval(handle);
  }, [load]);

  useEffect(() => {
    const stop = () => {
      abortRef.current?.abort();
      abortRef.current = null;
    };
    window.addEventListener(SESSION_ENDED_EVENT, stop);
    return () => {
      window.removeEventListener(SESSION_ENDED_EVENT, stop);
      stop();
    };
  }, []);

  const selectedRun = useMemo(() => {
    if (runId === 'active') {
      return runs.find(run => run.run_id === activeRunId) ?? null;
    }
    return runs.find(run => run.run_id === runId) ?? null;
  }, [runId, runs, activeRunId]);

  const meterPercent = useMemo(() => {
    if (!retention || retention.threshold_bytes <= 0) return 0;
    return Math.min(100, (retention.total_size_bytes / retention.threshold_bytes) * 100);
  }, [retention]);

  const runLabel = (run: TelemetryRunSummary) => {
    const state = run.run_id === activeRunId ? ' · LIVE' : (run.live ? ' · live' : '');
    return `${run.run_id}${state} · ${formatBytes(run.size_bytes)} · ${formatAge(run.age_days)}`;
  };

  const withBusy = async (label: string, action: () => Promise<void>) => {
    setBusy(label);
    setNotice('');
    setError('');
    try {
      await action();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy('');
      await load(false);
    }
  };

  const handleDeleteSelected = () => {
    const target = selectedRun?.run_id;
    if (!target) {
      setError('Select a run first.');
      return;
    }
    if (target === activeRunId) {
      setError('The active boot run cannot be deleted while it is live.');
      return;
    }
    if (!window.confirm(`Delete telemetry run ${target}? This cannot be undone.`)) {
      return;
    }
    void withBusy('delete', async () => {
      const result = await api.telemetryDelete([target]);
      if (!result.ok) throw new Error(result.error || 'Delete failed.');
      setNotice(`Deleted ${target} · freed ${formatBytes(result.freed_bytes || 0)}.`);
      setRunId('active');
    });
  };

  const handleDeleteExpired = () => {
    const expired = retention?.expired_runs ?? [];
    if (!expired.length) {
      setError('No expired runs (> 20 days) were found.');
      return;
    }
    if (!window.confirm(
      `Delete ${expired.length} expired run(s) older than 20 days? This cannot be undone.`
    )) {
      return;
    }
    void withBusy('expired', async () => {
      const result = await api.telemetryDeleteExpired();
      if (!result.ok) throw new Error(result.error || 'Delete failed.');
      setNotice(`Deleted ${result.deleted?.length ?? 0} expired run(s) · freed ${formatBytes(result.freed_bytes || 0)}.`);
      setAlertDismissed(true);
    });
  };

  const handleCompress = () => {
    if (!window.confirm('Gzip every closed run older than 7 days? Streams stay readable in the inspector.')) {
      return;
    }
    void withBusy('compress', async () => {
      const result = await api.telemetryCompress(7);
      if (!result.ok) throw new Error(result.error || 'Compression failed.');
      setNotice(`Compressed ${result.compressed?.length ?? 0} run(s) · reclaimed ${formatBytes(result.saved_bytes || 0)}.`);
    });
  };

  const handleAddNote = () => {
    if (!note.trim()) return;
    void withBusy('note', async () => {
      const result = await api.telemetryNote(
        note.trim(),
        tags.split(',').map(tag => tag.trim()).filter(Boolean)
      );
      if (!result.ok) throw new Error(result.error || 'Note write failed.');
      setNote('');
      setTags('');
      setNotice('Research note appended to research_notes.jsonl.');
      setRunId('active');
    });
  };

  const exportHref = api.telemetryExportUrl(runId, subsystem);

  return (
    <div className="flex h-[56vh] min-h-0 flex-col gap-2 bg-slate-950 px-3 py-2 font-mono text-[11px] text-slate-300">
      {/* Run selector + disk meter */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="flex items-center gap-1.5 text-slate-400">
          <Server className="h-3.5 w-3.5 text-emerald-400" />
          Run
        </span>
        <select
          id="telemetry-run-selector"
          value={runId}
          onChange={event => setRunId(event.target.value)}
          className="min-h-8 max-w-[360px] flex-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-200"
        >
          <option value="active">
            {activeRunId ? `Active boot · ${activeRunId}` : 'Active boot · none'}
          </option>
          {runs.filter(run => run.run_id !== activeRunId).map(run => (
            <option key={run.run_id} value={run.run_id}>{runLabel(run)}</option>
          ))}
        </select>
        <button
          type="button"
          onClick={() => void load()}
          className="flex min-h-8 items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-300 hover:border-emerald-500/60 hover:text-white"
          title="Refresh runs and events"
        >
          {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
          Refresh
        </button>
        <button
          type="button"
          onClick={() => {
            void downloadWithAuth(
              exportHref,
              `telemetry_${runId}_${subsystem}.jsonl`,
            );
          }}
          className="flex min-h-8 items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-300 hover:border-sky-500/60 hover:text-white"
          title="Download the selected run/stream as JSON Lines"
        >
          <Download className="h-3.5 w-3.5" /> Export JSONL
        </button>
        <button
          type="button"
          onClick={handleCompress}
          disabled={busy !== ''}
          className="flex min-h-8 items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-300 hover:border-amber-500/60 hover:text-white disabled:opacity-50"
          title="Gzip closed runs older than 7 days"
        >
          <Archive className="h-3.5 w-3.5" /> Compress old
        </button>
        <button
          type="button"
          onClick={handleDeleteSelected}
          disabled={busy !== ''}
          className="flex min-h-8 items-center gap-1 rounded border border-red-900/70 bg-red-950/40 px-2 py-1 text-red-300 hover:border-red-500/70 disabled:opacity-50"
          title="Delete the selected run"
        >
          <Trash2 className="h-3.5 w-3.5" /> Delete run
        </button>
      </div>

      {/* Local disk meter */}
      <div className="flex flex-wrap items-center gap-3 rounded border border-slate-800 bg-slate-900/50 px-2 py-1.5">
        <span className="flex items-center gap-1.5 text-slate-400">
          <HardDrive className="h-3.5 w-3.5 text-sky-400" /> Local logs
        </span>
        <span className="text-slate-200">
          {retention ? `${retention.total_size_mb.toFixed(2)} MB / ${retention.threshold_mb.toFixed(0)} MB` : '—'}
        </span>
        <div className="h-1.5 min-w-[120px] flex-1 overflow-hidden rounded bg-slate-800">
          <div
            className={`h-full ${retention?.triggered ? 'bg-red-500' : 'bg-emerald-500'}`}
            style={{ width: `${meterPercent}%` }}
          />
        </div>
        <span className="truncate text-slate-500" title={retention?.logs_root}>
          {retention?.logs_root ?? 'logs/'}
        </span>
        {retention?.active_run_id && (
          <span className="text-emerald-400">● {retention.active_run_id}</span>
        )}
      </div>

      {/* Retention alert */}
      {retention?.triggered && !alertDismissed && (
        <div className="flex flex-wrap items-center gap-2 rounded border border-red-800/80 bg-red-950/50 px-2 py-1.5 text-red-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-red-400" />
          <span className="min-w-0 flex-1">
            Storage ≥ 50MB with runs &gt; 20 days old — Delete old files?
            {' '}({retention.expired_runs.length} expired)
          </span>
          <button
            type="button"
            onClick={handleDeleteExpired}
            disabled={busy !== ''}
            className="rounded bg-red-600 px-2 py-1 font-semibold text-white hover:bg-red-500 disabled:opacity-50"
          >
            Review &amp; Delete Expired
          </button>
          <button
            type="button"
            onClick={handleCompress}
            disabled={busy !== ''}
            className="rounded border border-red-700 px-2 py-1 text-red-200 hover:bg-red-900/50 disabled:opacity-50"
          >
            Compress Old Runs
          </button>
          <button
            type="button"
            onClick={() => setAlertDismissed(true)}
            className="rounded p-1 text-red-300 hover:bg-red-900/50"
            title="Dismiss this alert"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Subsystem tabs + search */}
      <div className="flex flex-wrap items-center gap-1.5">
        <div className="no-scrollbar flex min-w-0 flex-1 items-center gap-1 overflow-x-auto">
          {SUBSYSTEM_TABS.map(tab => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setSubsystem(tab.id)}
              className={`shrink-0 rounded border px-2 py-1 text-[10px] font-semibold transition-colors ${
                subsystem === tab.id
                  ? 'border-emerald-500/60 bg-emerald-600/20 text-emerald-200'
                  : 'border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-1.5">
          <Search className="h-3 w-3 text-slate-500" />
          <input
            value={query}
            onChange={event => setQuery(event.target.value)}
            onKeyDown={event => {
              if (event.key === 'Enter') setAppliedQuery(query.trim());
            }}
            placeholder="Search timestamps / keywords…"
            className="min-h-7 w-[210px] bg-transparent text-[11px] text-slate-200 placeholder:text-slate-600 focus:outline-none"
          />
          {query && (
            <button
              type="button"
              onClick={() => { setQuery(''); setAppliedQuery(''); }}
              className="text-slate-500 hover:text-slate-200"
              title="Clear search"
            >
              <X className="h-3 w-3" />
            </button>
          )}
          <button
            type="button"
            onClick={() => setAppliedQuery(query.trim())}
            className="rounded px-1.5 py-0.5 text-slate-400 hover:bg-slate-800 hover:text-white"
          >
            <ChevronRight className="h-3 w-3" />
          </button>
        </div>
      </div>

      {/* User note writer */}
      <div className="flex flex-wrap items-center gap-1.5 rounded border border-slate-800 bg-slate-900/40 px-2 py-1.5">
        <Plus className="h-3.5 w-3.5 shrink-0 text-amber-400" />
        <input
          value={note}
          onChange={event => setNote(event.target.value)}
          onKeyDown={event => {
            if (event.key === 'Enter') handleAddNote();
          }}
          placeholder="Add research note to this boot's research_notes.jsonl…"
          className="min-h-7 min-w-[220px] flex-1 rounded bg-slate-950 px-2 text-[11px] text-slate-200 placeholder:text-slate-600 focus:outline-none"
        />
        <input
          value={tags}
          onChange={event => setTags(event.target.value)}
          placeholder="tags, comma-separated"
          className="min-h-7 w-[160px] rounded bg-slate-950 px-2 text-[11px] text-slate-300 placeholder:text-slate-600 focus:outline-none"
        />
        <button
          type="button"
          onClick={handleAddNote}
          disabled={!note.trim() || busy !== ''}
          className="rounded bg-amber-600 px-2 py-1 font-semibold text-slate-950 hover:bg-amber-500 disabled:opacity-50"
        >
          {busy === 'note' ? 'Writing…' : 'Add Note'}
        </button>
      </div>

      {(notice || error) && (
        <div className={`rounded border px-2 py-1 ${
          error
            ? 'border-red-800/80 bg-red-950/40 text-red-300'
            : 'border-emerald-800/80 bg-emerald-950/40 text-emerald-300'
        }`}>
          {error || notice}
        </div>
      )}

      {/* Event stream */}
      <div className="min-h-0 flex-1 overflow-y-auto rounded border border-slate-800 bg-slate-950">
        {loading && events.length === 0 ? (
          <div className="flex items-center gap-2 p-3 text-slate-500">
            <Loader2 className="h-3.5 w-3.5 animate-spin" /> Reading local telemetry…
          </div>
        ) : events.length === 0 ? (
          <div className="p-3 text-slate-500">
            No events match this run, subsystem and search.
          </div>
        ) : (
          events.map((event, index) => (
            <details
              key={`${event.ts}-${event.subsystem}-${index}`}
              className="group border-b border-slate-900/80 px-2 py-1 last:border-0"
            >
              <summary className="flex cursor-pointer items-start gap-2 marker:hidden">
                <span className="shrink-0 text-slate-600">{event.ts?.replace('T', ' ').replace('Z', '')}</span>
                <span className="shrink-0 rounded bg-slate-900 px-1.5 text-[9px] uppercase tracking-wide text-slate-400">
                  {event.subsystem}
                </span>
                <span className={`min-w-0 flex-1 ${LEVEL_CLASS[event.level] ?? 'text-slate-300'}`}>
                  {event.event}
                </span>
                <span className="max-w-[38%] shrink-0 truncate text-[10px] text-slate-600">
                  {compactJson(event.data, 120)}
                </span>
              </summary>
              <pre className="mt-1 max-h-40 overflow-y-auto whitespace-pre-wrap break-words rounded bg-slate-900/70 p-2 text-[10px] leading-snug text-slate-400">
                {compactJson(event.data, 4000)}
              </pre>
            </details>
          ))
        )}
      </div>
    </div>
  );
}
