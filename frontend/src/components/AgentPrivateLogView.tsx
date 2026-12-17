import { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  CalendarClock,
  Database,
  Loader2,
  RefreshCw,
} from 'lucide-react';

import {
  api,
  type DeliberationRunSummary,
  type PersonalLogEntry,
  type PersonalLogResponse,
} from '../api';
import {
  generatePyvisHtml,
  type GraphEdgeData,
  type GraphNodeData,
} from '../graph/vis';

type Stance = PersonalLogEntry['stance'];

/** §12.2's stance palette: support green, conflict red, reframe violet,
 *  neutral slate, self purple. */
const STANCE_COLOR: Record<Stance, string> = {
  support: '#10B981',
  conflict: '#EF4444',
  reframe: '#8B5CF6',
  neutral: '#64748B',
  self: '#A855F7',
};

const STANCE_ORDER: Stance[] = [
  'support',
  'conflict',
  'reframe',
  'neutral',
  'self',
];

const STANCE_LABEL: Record<Stance, string> = {
  support: 'Support',
  conflict: 'Conflict',
  reframe: 'Reframe',
  neutral: 'Neutral',
  self: 'Self',
};

const PRIVATE_MESSAGE = 'TALOS_PRIVATE_LOG_NODE_SELECTED';

function stanceColor(stance: string): string {
  return STANCE_COLOR[stance as Stance] ?? '#64748B';
}

function stanceLabel(stance: string): string {
  return STANCE_LABEL[stance as Stance] ?? stance;
}

export interface AgentPrivateLogViewProps {
  user: string;
  project: string;
  personaFolder?: string;
  agentId: string;
  agentLabel: string;
  /** Stable suffix for ids; every workspace stays mounted. */
  domSuffix: string;
  /** Bumped by the studio's reload so a refreshed vault shows new runs. */
  refreshSeq?: number;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
}

/** The selected agent's private memory graph and observations.
 *
 * The data is the real §11.6 read model: the newest saved run whose roster
 * names this agent, falling back to an explicit run picker. A private log is
 * the only surface that renders `note`; it never enters a public transcript.
 */
export default function AgentPrivateLogView({
  user,
  project,
  personaFolder,
  agentId,
  agentLabel,
  domSuffix,
  refreshSeq = 0,
  onLog,
}: AgentPrivateLogViewProps) {
  const suffix = domSuffix;
  const [runs, setRuns] = useState<DeliberationRunSummary[]>([]);
  const [runsLoading, setRunsLoading] = useState(true);
  const [runsError, setRunsError] = useState<string | null>(null);
  const [runDir, setRunDir] = useState('');
  const [log, setLog] = useState<PersonalLogResponse | null>(null);
  const [logLoading, setLogLoading] = useState(false);
  const [logError, setLogError] = useState<string | null>(null);
  const [localRefresh, setLocalRefresh] = useState(0);
  const [filters, setFilters] = useState<Record<Stance, boolean>>({
    support: true,
    conflict: true,
    reframe: true,
    neutral: true,
    self: true,
  });

  // A run list is user/project/agent scoped. On every refresh the current
  // pick survives if it is still on the roster; otherwise the newest run is
  // selected.
  useEffect(() => {
    if (!user || !project || !agentId) {
      setRuns([]);
      setRunDir('');
      setRunsError('Choose a user and project before reading a private log.');
      setRunsLoading(false);
      return;
    }
    let cancelled = false;
    setRunsLoading(true);
    setRunsError(null);
    api.listDeliberationRuns(user, project, agentId, personaFolder)
      .then(res => {
        if (cancelled) return;
        if (!res.ok) {
          throw new Error(res.error || 'This agent\'s runs could not be listed.');
        }
        const list = res.runs ?? [];
        setRuns(list);
        setRunDir(current => (
          list.some(run => run.run_dir === current)
            ? current
            : list[0]?.run_dir ?? ''
        ));
      })
      .catch(err => {
        if (cancelled) return;
        const message = err instanceof Error ? err.message : String(err);
        setRuns([]);
        setRunDir('');
        setRunsError(message);
        onLog?.(`Private log runs failed for ${agentId}: ${message}`, 'warn');
      })
      .finally(() => {
        if (!cancelled) setRunsLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [agentId, onLog, personaFolder, project, user, refreshSeq, localRefresh]);

  useEffect(() => {
    if (!runDir || !user || !project || !agentId) {
      setLog(null);
      setLogError(null);
      return;
    }
    let cancelled = false;
    setLogLoading(true);
    setLogError(null);
    api.getPersonalLog(user, project, runDir, agentId, personaFolder)
      .then(res => {
        if (cancelled) return;
        if (!res.ok) {
          throw new Error(res.error || 'The private log could not be read.');
        }
        setLog(res);
      })
      .catch(err => {
        if (cancelled) return;
        const message = err instanceof Error ? err.message : String(err);
        setLog(null);
        setLogError(message);
        onLog?.(`Private log read failed for ${agentId}: ${message}`, 'warn');
      })
      .finally(() => {
        if (!cancelled) setLogLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [agentId, onLog, personaFolder, project, runDir, user]);

  const entries = useMemo(
    () => (log?.entries ?? []).filter(entry => filters[entry.stance] !== false),
    [log, filters]
  );

  const graphHtml = useMemo(() => {
    if (!entries.length) return '';
    const center: GraphNodeData = {
      id: 'private-agent',
      label: agentLabel,
      type: 'schema:Person',
      color: '#0EA5E9',
    };
    const nodes: GraphNodeData[] = [center];
    const edges: GraphEdgeData[] = [];
    for (const entry of entries) {
      const nodeId = `turn-${String(entry.turn).padStart(3, '0')}`;
      const color = stanceColor(entry.stance);
      nodes.push({
        id: nodeId,
        label: `Turn ${String(entry.turn).padStart(3, '0')} · ${entry.speaker_label}`,
        type: 'ibis:Position',
        color,
      });
      edges.push({
        source: center.id,
        target: nodeId,
        label: entry.stance,
        type: 'ibis:respondsTo',
        color,
      });
    }
    // No in-frame legend: the stance filters directly above the graph already
    // label every color, and the overlay would cover the lower nodes.
    return generatePyvisHtml(nodes, edges, PRIVATE_MESSAGE, true, []);
  }, [agentLabel, entries]);

  const selectedRun = runs.find(run => run.run_dir === runDir) ?? null;
  const pending = !!log && log.pending === true;
  const totalEntries = log?.entries?.length ?? 0;

  let status: string;
  if (runsLoading) status = 'Finding this agent\'s runs…';
  else if (runsError) status = runsError;
  else if (runs.length === 0) status = 'No saved runs include this agent yet.';
  else if (logLoading) status = 'Reading the private log…';
  else if (logError) status = logError;
  else if (pending) status = 'No observations yet.';
  else if (!log) status = 'Select a run to read its private log.';
  else {
    status = `${totalEntries} observation${totalEntries === 1 ? '' : 's'}`
      + ` · ${log.turns_observed ?? 0} turns observed`
      + (log.updated ? ` · updated ${log.updated}` : '');
  }

  return (
    <div
      id={`agent-private-dashboard-${suffix}`}
      className="flex h-full min-h-0 flex-col rounded-xl border border-slate-800 bg-slate-900/70"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-3 py-2">
        <span className="flex items-center gap-1.5 text-[10px] font-mono uppercase tracking-wider text-slate-400">
          <Database className="h-3 w-3 text-sky-400" />
          Private log graph
        </span>
        <div className="flex min-w-0 items-center gap-1.5">
          {runs.length > 0 && (
            <select
              id={`agent-private-run-select-${suffix}`}
              value={runDir}
              onChange={event => setRunDir(event.target.value)}
              aria-label="Private log run"
              title={selectedRun
                ? `${selectedRun.run_id} · ${selectedRun.status}`
                : 'Choose a run'}
              className="max-w-[180px] rounded-md border border-slate-700 bg-slate-950 px-1.5 py-1 font-mono text-[10px] text-slate-300 focus:border-sky-500/60 focus:outline-none"
            >
              {runs.map(run => (
                <option key={run.run_dir} value={run.run_dir}>
                  {(run.topic || run.run_id).slice(0, 42)}
                  {run.status ? ` · ${run.status}` : ''}
                </option>
              ))}
            </select>
          )}
          <button
            type="button"
            id={`agent-private-refresh-${suffix}`}
            onClick={() => setLocalRefresh(seq => seq + 1)}
            disabled={runsLoading || logLoading}
            title="Re-read the run list and private log"
            aria-label="Refresh the private log"
            className="flex h-6 w-6 items-center justify-center rounded-md border border-slate-700 bg-slate-800 text-slate-300 transition-colors hover:bg-slate-700 hover:text-white disabled:cursor-wait disabled:opacity-50 cursor-pointer"
          >
            <RefreshCw className={`h-3 w-3 ${
              runsLoading || logLoading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      <div className="min-h-0 flex-1 space-y-2 overflow-y-auto p-2.5">
        <div className="flex flex-wrap gap-1">
          {STANCE_ORDER.map(stance => (
            <label
              key={stance}
              className={`flex cursor-pointer items-center gap-1 rounded-full border px-1.5 py-0.5 text-[9px] font-mono transition-colors ${
                filters[stance]
                  ? 'border-slate-600 bg-slate-800/80 text-slate-200'
                  : 'border-slate-800 bg-slate-950 text-slate-600'
              }`}
            >
              <input
                id={`agent-private-filter-${stance}-${suffix}`}
                type="checkbox"
                checked={filters[stance]}
                onChange={() => setFilters(previous => ({
                  ...previous,
                  [stance]: !previous[stance],
                }))}
                className="h-2.5 w-2.5 accent-fuchsia-500"
              />
              <span
                className="h-2 w-2 rounded-full"
                style={{ background: STANCE_COLOR[stance] }}
              />
              {STANCE_LABEL[stance]}
            </label>
          ))}
        </div>

        {status && (
          <p
            id={`agent-private-status-${suffix}`}
            role={runsError || logError ? 'alert' : undefined}
            className={`text-[10px] leading-snug ${
              runsError || logError ? 'text-amber-300' : 'text-slate-500'
            }`}
          >
            {runsError || logError ? (
              <span className="flex items-start gap-1.5">
                <AlertCircle className="mt-0.5 h-3 w-3 shrink-0" />
                <span>{status}</span>
              </span>
            ) : status}
          </p>
        )}

        {selectedRun && (
          <p className="flex items-center gap-1 text-[9px] font-mono text-slate-600">
            <CalendarClock className="h-2.5 w-2.5 shrink-0" />
            <span className="truncate" title={selectedRun.run_dir}>
              {selectedRun.run_id}
              {selectedRun.started_at ? ` · ${selectedRun.started_at}` : ''}
            </span>
          </p>
        )}

        {logLoading && !log ? (
          <div className="flex items-center gap-2 py-6 text-xs text-slate-400">
            <Loader2 className="h-4 w-4 animate-spin text-sky-400" />
            Reading private observations…
          </div>
        ) : entries.length > 0 ? (
          <div className="overflow-hidden rounded-lg border border-slate-800 bg-slate-950">
            <iframe
              id={`agent-private-graph-${suffix}`}
              title={`${agentLabel} private memory graph`}
              srcDoc={graphHtml}
              className="h-[260px] w-full border-none bg-slate-950"
              sandbox="allow-scripts allow-modals"
            />
          </div>
        ) : (
          <div
            id={`agent-private-graph-empty-${suffix}`}
            className="flex h-[120px] flex-col items-center justify-center gap-1 rounded-lg border border-dashed border-slate-800 bg-slate-950/60 px-3 text-center"
          >
            <Database className="h-5 w-5 text-slate-700" />
            <p className="text-[11px] text-slate-500">
              {pending
                ? 'No observations yet.'
                : totalEntries > 0
                  ? 'Every stance is filtered out.'
                  : 'No private observations to draw.'}
            </p>
          </div>
        )}

        {entries.length > 0 && (
          <ol
            id={`agent-private-entries-${suffix}`}
            className="space-y-1.5"
          >
            {entries.map(entry => (
              <li
                key={entry.turn}
                data-private-turn={entry.turn}
                data-private-stance={entry.stance}
                className="rounded-lg border border-slate-800 bg-slate-950/80 p-2"
              >
                <div className="flex items-center gap-1.5">
                  <span className="font-mono text-[10px] font-semibold text-slate-300">
                    Turn {String(entry.turn).padStart(3, '0')}
                  </span>
                  <span className="truncate text-[10px] text-slate-400">
                    {entry.speaker_label}
                  </span>
                  <span
                    className="ml-auto shrink-0 rounded-full border px-1.5 py-0.5 text-[8px] font-mono uppercase tracking-wide"
                    style={{
                      borderColor: `${stanceColor(entry.stance)}66`,
                      backgroundColor: `${stanceColor(entry.stance)}1f`,
                      color: stanceColor(entry.stance),
                    }}
                  >
                    {stanceLabel(entry.stance)}
                  </span>
                  {entry.fallback && (
                    <span className="shrink-0 rounded-full border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 text-[8px] font-mono uppercase text-amber-300">
                      fallback
                    </span>
                  )}
                </div>
                <p className="mt-1 line-clamp-2 text-[10px] leading-snug text-slate-300">
                  {entry.public_claim}
                </p>
                <p className="mt-1 font-mono text-[9px] text-slate-500">
                  {entry.relation}
                  {entry.targets.length > 0
                    ? ` → ${entry.targets.join(', ')}`
                    : ''}
                </p>
                {entry.note && (
                  <p className="mt-1 rounded border-l-2 border-sky-500/40 pl-1.5 text-[10px] italic leading-snug text-sky-200/80">
                    {entry.note}
                  </p>
                )}
              </li>
            ))}
          </ol>
        )}

        {log?.log_path && (
          <code
            id={`agent-private-log-path-${suffix}`}
            className="block truncate text-[9px] font-mono text-slate-600"
            title={log.log_path}
          >
            {log.log_path}
          </code>
        )}
      </div>
    </div>
  );
}
