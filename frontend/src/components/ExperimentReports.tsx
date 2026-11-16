/** Browse the branching reports this project has produced.
 *
 * The list carries one row per report directory; `path` is an opaque handle
 * and is passed back untouched. The viewer shows the baseline, then each
 * branch with the event it received, and every turn through the shared card
 * so a report written before memory traces renders without chips or a cell
 * rather than crashing. */
import { useCallback, useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { api } from '../api';
import type {
  ExperimentReport,
  ExperimentReportBranch,
  ExperimentReportSummary,
  ExperimentReportTurn,
} from '../api';
import ExperimentTurnCard from './ExperimentTurnCard';

interface Props {
  user: string;
  project: string;
  refreshSeq?: number;
}

function branchTitle(branchId: string): string {
  return branchId.replace(/_/g, ' ');
}

function TurnList({
  turns,
  labels,
}: {
  turns: ExperimentReportTurn[] | undefined;
  labels: Record<string, string>;
}) {
  if (!turns || turns.length === 0) {
    return (
      <p className="px-2 py-2 text-xs text-slate-500">No turns recorded.</p>
    );
  }
  return (
    <div className="space-y-2">
      {turns.map((turn, position) => (
        <ExperimentTurnCard
          key={`${turn.branch_id}-${turn.step}-${position}`}
          phase="statement"
          index={turn.step}
          label={labels[turn.speaker] ?? turn.speaker}
          target={null}
          text={turn.utterance_text}
          memory={turn.memory ? [turn.memory] : []}
        />
      ))}
    </div>
  );
}

export default function ExperimentReports({
  user,
  project,
  refreshSeq = 0,
}: Props) {
  const [reports, setReports] = useState<ExperimentReportSummary[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [report, setReport] = useState<ExperimentReport | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [localSeq, setLocalSeq] = useState(0);

  const load = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const response = await api.listExperimentReports(user, project);
      if (!response.ok) {
        setError(response.error ?? 'Could not read the branching reports.');
        setReports([]);
      } else {
        setReports(response.reports ?? []);
      }
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
      setReports([]);
    } finally {
      setIsLoading(false);
    }
  }, [user, project]);

  useEffect(() => {
    void load();
  }, [load, refreshSeq, localSeq]);

  const openReport = async (path: string) => {
    setSelectedPath(path);
    setReport(null);
    setDetailError(null);
    try {
      const response = await api.getExperimentReport(user, project, path);
      if (!response.ok || !response.report) {
        setDetailError(response.error ?? 'Could not read this report.');
        return;
      }
      setReport(response.report);
    } catch (exc) {
      setDetailError(exc instanceof Error ? exc.message : String(exc));
    }
  };

  const labels: Record<string, string> = {};
  for (const [agentId, agent] of Object.entries(report?.agents ?? {})) {
    labels[agentId] = agent.label || agentId;
  }
  const branches: Record<string, ExperimentReportBranch> =
    report?.branches ?? {};

  return (
    <div className="flex h-full min-h-0 flex-col gap-3 overflow-hidden md:flex-row">
      <div className="flex min-h-0 w-full flex-col gap-2 overflow-hidden md:w-[38%]">
        <div className="flex items-center gap-2">
          <button
            type="button"
            id="experiment-reports-refresh"
            onClick={() => setLocalSeq(seq => seq + 1)}
            disabled={isLoading}
            className="flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[10px] font-semibold text-slate-200 transition-colors hover:bg-slate-800 disabled:opacity-50 cursor-pointer"
          >
            <RefreshCw className={`h-3 w-3 ${isLoading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          <span className="text-[10px] text-slate-500">
            {reports.length} report{reports.length === 1 ? '' : 's'}
          </span>
        </div>

        {error && (
          <p className="rounded-md border border-red-500/40 bg-red-500/10 px-2 py-1.5 text-xs text-red-200">
            {error}
          </p>
        )}

        <ul
          id="experiment-reports-list"
          className="min-h-0 flex-1 overflow-auto rounded-lg border border-slate-800 bg-slate-900/50 p-1.5"
        >
          {reports.length === 0 && !error && !isLoading && (
            <li className="px-2 py-3 text-xs text-slate-500">
              No branching reports yet — run the branching CLI for this
              project.
            </li>
          )}
          {reports.map(row => (
            <li key={row.path}>
              <button
                type="button"
                data-report-row={row.run_id}
                onClick={() => void openReport(row.path)}
                disabled={Boolean(row.error)}
                className={`w-full rounded-md px-2 py-2 text-left transition-colors hover:bg-slate-800/70 disabled:opacity-60 cursor-pointer disabled:cursor-default ${
                  selectedPath === row.path ? 'bg-slate-800/90' : ''
                }`}
              >
                <div className="flex items-baseline gap-2">
                  <span className="truncate text-[11px] font-semibold text-slate-200">
                    {row.run_id}
                  </span>
                  <span className="ml-auto shrink-0 font-mono text-[9px] text-slate-500">
                    {row.generated_at}
                  </span>
                </div>
                <div className="mt-0.5 truncate text-[10px] text-slate-400">
                  {row.topic || '(no topic)'}
                </div>
                <div className="mt-0.5 text-[10px] text-slate-500">
                  {row.turns} turn{row.turns === 1 ? '' : 's'} · mean
                  divergence{' '}
                  {row.mean_divergence === null
                    ? 'not counted'
                    : row.mean_divergence.toFixed(3)}
                </div>
                {row.error ? (
                  <div className="mt-0.5 text-[9px] text-rose-400">
                    {row.error}
                  </div>
                ) : null}
              </button>
            </li>
          ))}
        </ul>
      </div>

      <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-2 overflow-hidden">
        {detailError && (
          <p className="rounded-md border border-red-500/40 bg-red-500/10 px-2 py-1.5 text-xs text-red-200">
            {detailError}
          </p>
        )}
        {report ? (
          <div
            id="experiment-report-detail"
            className="min-h-0 flex-1 space-y-4 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-3"
          >
            <header>
              <h3 className="text-sm font-bold text-slate-100">
                {report.topic || report.run_id || 'Branching report'}
              </h3>
              <p className="mt-0.5 font-mono text-[10px] text-slate-500">
                {[report.run_id, report.generated_at]
                  .filter(Boolean)
                  .join(' · ')}
                {report.divergence
                  ? ` · mean divergence ${report.divergence.mean_divergence}`
                  : ''}
              </p>
            </header>
            <section>
              <h4 className="mb-1.5 text-[11px] font-bold uppercase tracking-wide text-slate-400">
                Baseline
              </h4>
              <TurnList turns={report.baseline?.turns} labels={labels} />
            </section>
            {Object.entries(branches).map(([branchId, branch]) => (
              <section key={branchId}>
                <h4 className="mb-1 text-[11px] font-bold uppercase tracking-wide text-slate-400">
                  {branchTitle(branchId)}
                </h4>
                <p className="mb-1.5 break-words text-[11px] text-slate-300">
                  <span className="font-semibold text-amber-300">Event:</span>{' '}
                  {branch.event || '(no event recorded)'}
                </p>
                <TurnList turns={branch.turns} labels={labels} />
              </section>
            ))}
          </div>
        ) : (
          !detailError && (
            <p className="rounded-lg border border-dashed border-slate-800 px-3 py-6 text-center text-xs text-slate-500">
              Select a report to read its baseline and branches.
            </p>
          )
        )}
      </div>
    </div>
  );
}
