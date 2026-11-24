import { useCallback, useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { api } from '../api';
import type {
  ExperimentLogDetail,
  ExperimentLogSummary,
} from '../api';
import ExperimentTurnCard from './ExperimentTurnCard';
import ApopsisLiveView from './ApopsisLiveView';

interface Props {
  user: string;
  project: string;
  refreshSeq: number;
}

const STATUS_TONE: Record<string, string> = {
  complete: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200',
  cancelled: 'border-amber-500/40 bg-amber-500/10 text-amber-200',
  failed: 'border-red-500/40 bg-red-500/10 text-red-200',
};

/** Every experiment log in the vault, with one log's raw Markdown on demand.
 *
 * A read failure is shown as an error block, never an empty list: an empty
 * list means "no logs yet", and the two must not look the same. */
export default function ExperimentLogBrowser({
  user,
  project,
  refreshSeq,
}: Props) {
  const [logs, setLogs] = useState<ExperimentLogSummary[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [detail, setDetail] = useState<ExperimentLogDetail | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [view, setView] = useState<'raw' | 'sources' | 'apopsis'>('raw');
  const [localSeq, setLocalSeq] = useState(0);
  const viewOptions: Array<'raw' | 'sources' | 'apopsis'> = (
    detail?.apopsis?.snapshot
      ? ['raw', 'sources', 'apopsis']
      : ['raw', 'sources']
  );

  const load = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const response = await api.listExperimentLogs(user, project);
      if (!response.ok) {
        setError(response.error ?? 'Could not read the experiment logs.');
        setLogs([]);
      } else {
        setLogs(response.logs ?? []);
      }
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
      setLogs([]);
    } finally {
      setIsLoading(false);
    }
  }, [user, project]);

  useEffect(() => {
    void load();
  }, [load, refreshSeq, localSeq]);

  const openLog = async (path: string) => {
    setSelectedPath(path);
    setDetail(null);
    setDetailError(null);
    setView('raw');
    try {
      const response = await api.getExperimentLog(user, project, path);
      if (!response.ok) {
        setDetailError(response.error ?? 'Could not read this log.');
        return;
      }
      setDetail(response);
      setView(response.apopsis?.snapshot ? 'apopsis' : 'raw');
    } catch (exc) {
      setDetailError(exc instanceof Error ? exc.message : String(exc));
    }
  };

  return (
    <div className="flex min-h-0 flex-1 gap-3 overflow-hidden">
      <div className="flex w-[45%] min-w-0 flex-col gap-2 overflow-hidden">
        <div className="flex items-center gap-2">
          <button
            type="button"
            id="experiment-logs-refresh"
            onClick={() => setLocalSeq(seq => seq + 1)}
            disabled={isLoading}
            className="flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[10px] font-semibold text-slate-200 transition-colors hover:bg-slate-800 disabled:opacity-50 cursor-pointer"
          >
            <RefreshCw className={`h-3 w-3 ${isLoading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          <span className="text-[10px] text-slate-500">
            {logs.length} log{logs.length === 1 ? '' : 's'}
          </span>
        </div>

        {error && (
          <p className="rounded-md border border-red-500/40 bg-red-500/10 px-2 py-1.5 text-xs text-red-200">
            {error}
          </p>
        )}

        <ul
          id="experiment-logs-list"
          className="min-h-0 flex-1 overflow-auto rounded-lg border border-slate-800 bg-slate-900/50 p-1.5"
        >
          {logs.length === 0 && !error && !isLoading && (
            <li className="px-2 py-3 text-xs text-slate-500">
              No experiment logs yet — run one from the Setup tab.
            </li>
          )}
          {logs.map(log => (
            <li key={log.path}>
              <button
                type="button"
                onClick={() => void openLog(log.path)}
                className={`w-full rounded-md px-2 py-2 text-left transition-colors hover:bg-slate-800/70 cursor-pointer ${
                  selectedPath === log.path ? 'bg-slate-800/90' : ''
                }`}
              >
                <div className="flex items-center gap-2">
                  <span className="truncate text-[11px] font-semibold text-slate-200">
                    {log.scenario}
                  </span>
                  <span className="text-[10px] text-slate-500">
                    · {log.schema}
                  </span>
                  <span
                    className={`ml-auto rounded-full border px-1.5 py-0.5 text-[9px] uppercase ${
                      STATUS_TONE[log.last_status] ??
                      'border-slate-600 bg-slate-800 text-slate-300'
                    }`}
                  >
                    {log.last_status}
                  </span>
                </div>
                <div className="mt-0.5 truncate font-mono text-[9px] text-slate-500">
                  {log.path}
                </div>
                <div className="mt-0.5 text-[10px] text-slate-400">
                  {log.run_count} run{log.run_count === 1 ? '' : 's'} ·{' '}
                  {log.last_run_at}
                </div>
              </button>
            </li>
          ))}
        </ul>
      </div>

      <div className="flex min-w-0 flex-1 flex-col gap-2 overflow-hidden">
        {detailError && (
          <p className="rounded-md border border-red-500/40 bg-red-500/10 px-2 py-1.5 text-xs text-red-200">
            {detailError}
          </p>
        )}
        {detail ? (
          <div
            id="experiment-log-detail"
            className="flex min-h-0 flex-1 flex-col gap-2 overflow-hidden"
          >
            <code className="truncate rounded bg-slate-900 px-2 py-1 font-mono text-[10px] text-slate-300">
              {detail.path}
            </code>
            <div className="flex flex-wrap gap-1.5">
              {(detail.runs ?? []).map(run => (
                <span
                  key={`${run.run_id}-${run.started_at}`}
                  className={`rounded-full border px-2 py-0.5 text-[10px] ${
                    STATUS_TONE[run.status] ??
                    'border-slate-600 bg-slate-800 text-slate-300'
                  }`}
                >
                  {run.run_id} · {run.status} · {run.turns.length} turns
                </span>
              ))}
            </div>
            <div className="flex items-center gap-1">
              {viewOptions.map(option => (
                <button
                  key={option}
                  type="button"
                  id={`experiment-log-view-${option}`}
                  aria-pressed={view === option}
                  onClick={() => setView(option)}
                  className={`rounded-md px-2 py-1 text-[10px] font-semibold transition-colors cursor-pointer ${
                    view === option
                      ? 'bg-slate-800 text-slate-100'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {option === 'raw'
                    ? 'Raw'
                    : option === 'sources'
                      ? 'Sources'
                      : 'Apopsis'}
                </button>
              ))}
              <span className="ml-auto font-mono text-[9px] text-slate-500">
                {(detail.memory ?? []).length} trace
                {(detail.memory ?? []).length === 1 ? '' : 's'}
              </span>
            </div>
            {view === 'raw' ? (
              <pre className="min-h-0 flex-1 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-[11px] leading-relaxed text-slate-200">
                {detail.raw}
              </pre>
            ) : view === 'apopsis' && detail.apopsis?.snapshot ? (
              <div
                id="experiment-log-apopsis"
                className="min-h-0 flex-1 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-2"
              >
                <ApopsisLiveView
                  snapshot={detail.apopsis.snapshot}
                  issue={detail.apopsis.snapshot.issue.label}
                  roster={detail.apopsis.snapshot.roster.agents}
                  source="local"
                  status="scored"
                  warnings={detail.apopsis.snapshot.warnings ?? []}
                  artifacts={
                    detail.apopsis.snapshot.artifacts ?? null}
                />
              </div>
            ) : (
              <div
                id="experiment-log-sources"
                className="min-h-0 flex-1 space-y-2 overflow-auto rounded-lg border border-slate-800 bg-slate-900/30 p-2"
              >
                {detail.memory_available ? (
                  (detail.memory ?? []).length > 0 ? (
                    (detail.memory ?? []).map((entry, position) => (
                      <ExperimentTurnCard
                        key={`${entry.phase}-${entry.index}-${position}`}
                        phase={entry.phase}
                        index={entry.index}
                        label={entry.label}
                        target={entry.target}
                        text={entry.text}
                        memory={[entry.trace]}
                      />
                    ))
                  ) : (
                    <p className="px-2 py-3 text-xs text-slate-500">
                      No memory traces were recorded for this run.
                    </p>
                  )
                ) : (
                  <p className="px-2 py-3 text-xs text-slate-500">
                    This run predates memory traces.
                  </p>
                )}
              </div>
            )}
          </div>
        ) : (
          !detailError && (
            <p className="rounded-lg border border-dashed border-slate-800 px-3 py-6 text-center text-xs text-slate-500">
              Select a log to read its exact Markdown.
            </p>
          )
        )}
      </div>
    </div>
  );
}
