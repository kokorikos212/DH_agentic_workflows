import { useCallback, useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { api } from '../api';
import type {
  DebateRunSummary,
  ExperimentLogDetail,
  ExperimentLogSummary,
} from '../api';
import ExperimentTurnCard from './ExperimentTurnCard';
import ApopsisLiveView from './ApopsisLiveView';
import DebateOverview from './DebateOverview';
import { formatApopsisMean } from './apopsisFormat';

interface Props {
  user: string;
  project: string;
  personaFolder?: string;
  refreshSeq: number;
}

type LogView = 'overview' | 'raw' | 'sources' | 'details';
type BrowserSource = 'logs' | 'debates';

const STATUS_TONE: Record<string, string> = {
  complete: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200',
  completed: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200',
  cancelled: 'border-amber-500/40 bg-amber-500/10 text-amber-200',
  stopped: 'border-amber-500/40 bg-amber-500/10 text-amber-200',
  failed: 'border-red-500/40 bg-red-500/10 text-red-200',
  running: 'border-sky-500/40 bg-sky-500/10 text-sky-200',
};

function viewLabel(view: LogView): string {
  if (view === 'overview') return 'Overview';
  if (view === 'details') return 'Scores';
  if (view === 'sources') return 'Sources';
  return 'Raw';
}

/** Every experiment log and saved deliberation run, with one detail at a time.
 *
 * Experiment logs read their Markdown and optional network Apopsis snapshot;
 * debate runs read a saved deliberation folder and get a snapshot built from
 * its artifacts on first open when live scoring was off. A read failure is
 * shown as an error block, never an empty list: an empty list means "nothing
 * has been saved yet", and the two must not look the same. */
export default function ExperimentLogBrowser({
  user,
  project,
  personaFolder,
  refreshSeq,
}: Props) {
  const [logs, setLogs] = useState<ExperimentLogSummary[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [debates, setDebates] = useState<DebateRunSummary[]>([]);
  const [debatesError, setDebatesError] = useState<string | null>(null);
  const [isLoadingDebates, setIsLoadingDebates] = useState(false);
  const [source, setSource] = useState<BrowserSource>('logs');
  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [detail, setDetail] = useState<ExperimentLogDetail | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [view, setView] = useState<LogView>('raw');
  const [localSeq, setLocalSeq] = useState(0);
  const isDebate = detail?.kind === 'debate-run';
  const viewOptions: LogView[] = detail?.apopsis?.snapshot
    ? (isDebate
        ? ['overview', 'raw', 'details']
        : ['overview', 'raw', 'sources', 'details'])
    : (isDebate ? ['raw'] : ['raw', 'sources']);
  const graphPreview = Boolean(
    detail
    && (detail.runs ?? []).some(run => run.turns.length === 0)
    && (detail.raw ?? '').includes('Graph preview only')
  );
  const currentError = source === 'logs' ? error : debatesError;
  const currentCount = source === 'logs' ? logs.length : debates.length;
  const currentLoading = source === 'logs' ? isLoading : isLoadingDebates;

  const load = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const response = await api.listExperimentLogs(
        user, project, personaFolder);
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
  }, [user, project, personaFolder]);

  const loadDebates = useCallback(async () => {
    setIsLoadingDebates(true);
    setDebatesError(null);
    try {
      const response = await api.listDeliberationDebateRuns(
        user, project, personaFolder);
      if (!response.ok) {
        setDebatesError(
          response.error ?? 'Could not read the saved deliberation runs.');
        setDebates([]);
      } else {
        setDebates(response.runs ?? []);
      }
    } catch (exc) {
      setDebatesError(exc instanceof Error ? exc.message : String(exc));
      setDebates([]);
    } finally {
      setIsLoadingDebates(false);
    }
  }, [user, project, personaFolder]);

  useEffect(() => {
    if (source === 'logs') void load();
    else void loadDebates();
  }, [source, load, loadDebates, refreshSeq, localSeq]);

  const changeSource = (next: BrowserSource) => {
    if (next === source) return;
    setSource(next);
    setSelectedPath(null);
    setDetail(null);
    setDetailError(null);
    setView('raw');
  };

  const openLog = async (path: string) => {
    setSelectedPath(path);
    setDetail(null);
    setDetailError(null);
    setView('raw');
    try {
      const response = await api.getExperimentLog(
        user, project, path, personaFolder);
      if (!response.ok) {
        setDetailError(response.error ?? 'Could not read this log.');
        return;
      }
      setDetail(response);
      setView(response.apopsis?.snapshot ? 'overview' : 'raw');
    } catch (exc) {
      setDetailError(exc instanceof Error ? exc.message : String(exc));
    }
  };

  const openDebate = async (runDir: string) => {
    setSelectedPath(runDir);
    setDetail(null);
    setDetailError(null);
    setView('raw');
    try {
      const response = await api.getDeliberationDebateRun(
        user, project, runDir, personaFolder);
      if (!response.ok) {
        setDetailError(response.error ?? 'Could not read this saved run.');
        return;
      }
      setDetail(response);
      const snapshot = response.apopsis?.snapshot;
      setView(snapshot ? 'overview' : 'raw');
      if (snapshot) {
        setDebates(previous => previous.map(row => (
          row.run_dir === runDir
            ? {
                ...row,
                has_snapshot: true,
                acceptance_mean: snapshot.acceptance_mean,
                quality_mean: snapshot.quality_mean,
                acceptance_median: snapshot.acceptance_median,
                quality_median: snapshot.quality_median,
                voted_turns: snapshot.voted_turns,
                total_turns: snapshot.total_turns,
                scored_positions: snapshot.scored_positions,
              }
            : row
        )));
      }
    } catch (exc) {
      setDetailError(exc instanceof Error ? exc.message : String(exc));
    }
  };

  return (
    <div className="flex min-h-0 flex-1 gap-3 overflow-hidden">
      <div
        className={`flex ${
          source === 'debates' ? 'w-[38%]' : 'w-[45%]'
        } min-w-0 flex-col gap-2 overflow-hidden`}
      >
        <div
          id="experiment-log-source"
          className="flex rounded-md border border-slate-800 bg-slate-950/60 p-0.5"
        >
          {(['logs', 'debates'] as const).map(value => (
            <button
              key={value}
              type="button"
              id={`experiment-log-source-${value}`}
              aria-pressed={source === value}
              onClick={() => changeSource(value)}
              className={`flex-1 rounded px-2 py-1 text-[10px] font-semibold transition-colors cursor-pointer ${
                source === value
                  ? 'bg-slate-800 text-slate-100'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {value === 'logs' ? 'Experiment logs' : 'Debate runs'}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            id="experiment-logs-refresh"
            onClick={() => setLocalSeq(seq => seq + 1)}
            disabled={currentLoading}
            className="flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[10px] font-semibold text-slate-200 transition-colors hover:bg-slate-800 disabled:opacity-50 cursor-pointer"
          >
            <RefreshCw className={`h-3 w-3 ${currentLoading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          <span className="text-[10px] text-slate-500">
            {currentCount}{' '}
            {source === 'logs'
              ? `log${currentCount === 1 ? '' : 's'}`
              : `run${currentCount === 1 ? '' : 's'}`}
          </span>
        </div>

        {currentError && (
          <p className="rounded-md border border-red-500/40 bg-red-500/10 px-2 py-1.5 text-xs text-red-200">
            {currentError}
          </p>
        )}

        <ul
          id="experiment-logs-list"
          data-source={source}
          className="min-h-0 flex-1 overflow-auto rounded-lg border border-slate-800 bg-slate-900/50 p-1.5"
        >
          {source === 'logs' ? (
            <>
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
            </>
          ) : (
            <>
              {debates.length === 0 && !debatesError && !isLoadingDebates && (
                <li className="px-2 py-3 text-xs text-slate-500">
                  No saved deliberation runs yet — run one from the Studio.
                </li>
              )}
              {debates.map(run => (
                <li key={run.run_dir}>
                  <button
                    type="button"
                    data-debate-row={run.run_id}
                    onClick={() => void openDebate(run.run_dir)}
                    className={`w-full rounded-md px-2 py-2 text-left transition-colors hover:bg-slate-800/70 cursor-pointer ${
                      selectedPath === run.run_dir ? 'bg-slate-800/90' : ''
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <span className="truncate text-[11px] font-semibold text-slate-200">
                        {run.topic || run.run_id}
                      </span>
                      <span
                        className={`ml-auto rounded-full border px-1.5 py-0.5 text-[9px] uppercase ${
                          STATUS_TONE[run.status] ??
                          'border-slate-600 bg-slate-800 text-slate-300'
                        }`}
                      >
                        {run.status || 'unknown'}
                      </span>
                    </div>
                    <div className="mt-0.5 truncate font-mono text-[9px] text-slate-500">
                      {run.run_dir}
                    </div>
                    <div className="mt-0.5 flex flex-wrap items-center gap-1 text-[10px] text-slate-400">
                      <span>
                        {run.turns} turn{run.turns === 1 ? '' : 's'}
                      </span>
                      <span>· {run.agents} agents</span>
                      <span
                        className={
                          run.has_snapshot
                            ? 'text-emerald-300'
                            : 'text-slate-500'
                        }
                      >
                        ·{' '}
                        {run.has_snapshot
                          ? `ACC ${formatApopsisMean(run.acceptance_mean)}${
                            typeof run.voted_turns === 'number'
                            && typeof run.total_turns === 'number'
                              ? ` (${run.voted_turns}/${run.total_turns} voted)`
                              : ''}`
                          : 'no snapshot'}
                      </span>
                      <span>· {run.started_at}</span>
                    </div>
                  </button>
                </li>
              ))}
            </>
          )}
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
            {!detail.apopsis?.snapshot && (
              <p
                id="experiment-log-no-snapshot"
                className="font-mono text-[9px] text-slate-500"
              >
                {isDebate
                  ? 'No saved Apopsis snapshot could be built for this run — '
                    + 'Raw shows the transcript.'
                  : 'No Apopsis snapshot for this run — Raw and Sources '
                    + 'remain available.'}
              </p>
            )}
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
                  {viewLabel(option)}
                </button>
              ))}
              <span className="ml-auto font-mono text-[9px] text-slate-500">
                {isDebate ? (
                  <>
                    {detail.debate?.turn_count
                      ?? detail.runs?.[0]?.turns.length
                      ?? 0}{' '}
                    turns · {detail.debate?.agent_count ?? 0} agents
                  </>
                ) : (
                  <>
                    {(detail.memory ?? []).length} trace
                    {(detail.memory ?? []).length === 1 ? '' : 's'}
                  </>
                )}
              </span>
            </div>
            {view === 'overview' && detail.apopsis?.snapshot ? (
              <DebateOverview
                detail={detail}
                snapshot={detail.apopsis.snapshot}
              />
            ) : view === 'details' && detail.apopsis?.snapshot ? (
              <div
                id="experiment-log-apopsis"
                className="min-h-0 flex-1 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-2"
              >
                <ApopsisLiveView
                  snapshot={detail.apopsis.snapshot}
                  issue={detail.apopsis.snapshot.issue.label}
                  roster={detail.apopsis.snapshot.roster.agents}
                  source={
                    detail.apopsis.snapshot.source
                    ?? detail.debate?.snapshot_source
                    ?? 'local'
                  }
                  status={detail.apopsis.snapshot.status ?? 'scored'}
                  warnings={detail.apopsis.snapshot.warnings ?? []}
                  artifacts={
                    detail.apopsis.snapshot.artifacts ?? null}
                />
              </div>
            ) : view === 'raw' ? (
              <pre className="min-h-0 flex-1 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-[11px] leading-relaxed text-slate-200">
                {detail.raw}
              </pre>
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
                    {graphPreview
                      ? 'This log is a graph preview: no provider calls, '
                        + 'turns or memory traces were recorded. Use Start '
                        + 'diffusion for a deliberative run.'
                      : 'This run predates memory traces.'}
                  </p>
                )}
              </div>
            )}
          </div>
        ) : (
          !detailError && (
            <p className="rounded-lg border border-dashed border-slate-800 px-3 py-6 text-center text-xs text-slate-500">
              {source === 'logs'
                ? 'Select a log to read its exact Markdown.'
                : 'Select a saved debate to open its overview.'}
            </p>
          )
        )}
      </div>
    </div>
  );
}
