import { useEffect, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Clock,
  Loader2,
  RefreshCw,
  Sparkles,
} from 'lucide-react';
import {
  STAGE_LABELS,
  STAGE_ORDER,
  formatDuration,
  type JobSnapshot,
  type JobStatus,
} from '../api';

interface JobProgressBannerProps {
  job: JobSnapshot;
  elapsedSeconds: number;
}

const STATUS_STYLES: Record<JobStatus, string> = {
  pending:
    'border-slate-600/70 bg-slate-800/60 text-slate-200',
  running:
    'border-cyan-700/70 bg-cyan-950/50 text-cyan-200',
  completed:
    'border-emerald-700/70 bg-emerald-950/50 text-emerald-200',
  failed:
    'border-rose-700/70 bg-rose-950/50 text-rose-200',
};

function formatStageOutput(output: unknown): string {
  if (output && typeof output === 'object' && !Array.isArray(output)) {
    const record = output as Record<string, unknown>;
    if (typeof record.reconstruction === 'string') {
      return record.reconstruction;
    }
  }
  try {
    return JSON.stringify(output, null, 2);
  } catch {
    return String(output);
  }
}

function formatCompletedTime(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return '';
  return parsed.toLocaleTimeString([], { hour12: false });
}

function formatDurationMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return '';
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}

function shortStageLabel(stage: string): string {
  const label = STAGE_LABELS[stage] ?? stage;
  return label.split(' — ')[0];
}

export default function JobProgressBanner({
  job,
  elapsedSeconds,
}: JobProgressBannerProps) {
  const active = job.status === 'pending' || job.status === 'running';
  const currentStage = job.current_stage || (job.status === 'pending' ? 'queued' : '');
  const stageIndex =
    job.status === 'completed'
      ? STAGE_ORDER.length
      : STAGE_ORDER.indexOf(currentStage as (typeof STAGE_ORDER)[number]);
  const outputs = job.stage_outputs ?? [];
  const latestOutput = outputs.length > 0 ? outputs[outputs.length - 1] : null;
  const [pinnedStage, setPinnedStage] = useState<string | null>(null);

  // A new job starts in auto-follow mode; selecting an earlier outcome pins
  // the view so later agents do not pull the user away while browsing.
  useEffect(() => {
    setPinnedStage(null);
  }, [job.job_id]);

  const pinnedOutput = pinnedStage
    ? outputs.find((item) => item.stage === pinnedStage) ?? null
    : null;
  const displayedOutput = pinnedOutput ?? latestOutput;
  const followingLatest = pinnedOutput === null;

  const selectStage = (stage: string) => {
    if (latestOutput?.stage === stage) setPinnedStage(null);
    else setPinnedStage(stage);
  };

  return (
    <section
      id="voter-alignment-job-banner"
      className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 shadow-lg shadow-slate-950/30"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-3">
          <div
            className={`mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border ${
              job.status === 'completed'
                ? 'border-emerald-800/60 bg-emerald-950/40 text-emerald-300'
                : job.status === 'failed'
                  ? 'border-rose-800/60 bg-rose-950/40 text-rose-300'
                  : 'border-cyan-800/60 bg-cyan-950/40 text-cyan-300'
            }`}
          >
            {job.status === 'completed' ? (
              <CheckCircle2 className="h-4 w-4" />
            ) : job.status === 'failed' ? (
              <AlertCircle className="h-4 w-4" />
            ) : (
              <Loader2 className="h-4 w-4 animate-spin" />
            )}
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-sm font-semibold text-white">
                Questionnaire Generation
              </h2>
              <span
                className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider ${
                  STATUS_STYLES[job.status]
                }`}
              >
                {job.status === 'pending' && (
                  <RefreshCw className="h-2.5 w-2.5" />
                )}
                {job.status}
              </span>
              <span className="inline-flex items-center gap-1 rounded-full border border-slate-700 bg-slate-950 px-2 py-0.5 font-mono text-[10px] text-slate-300">
                <Clock className="h-2.5 w-2.5" />
                {formatDuration(elapsedSeconds)}
              </span>
            </div>
            <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[10px] text-slate-500">
              <span className="select-all text-slate-300">job_id: {job.job_id}</span>
              <span>speaker: {job.speaker_id}</span>
              <span>
                stage:{' '}
                <span className="text-cyan-300">
                  {currentStage || '—'}
                </span>
              </span>
            </div>
          </div>
        </div>
        {active && (
          <span className="text-[10px] font-mono text-slate-500">
            polling every 6 s · reload safe
          </span>
        )}
      </div>

      {job.error && (
        <div className="mt-3 flex items-start gap-2 rounded-lg border border-rose-800/60 bg-rose-950/30 px-3 py-2 text-xs text-rose-200">
          <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span className="break-words">{job.error}</span>
        </div>
      )}

      <ol className="mt-4 flex flex-wrap gap-1.5">
        {STAGE_ORDER.map((stage, index) => {
          const done = stageIndex > index || job.status === 'completed';
          const current =
            job.status === 'running' && stageIndex === index;
          const failedHere =
            job.status === 'failed' && currentStage === stage;
          const classes = done
            ? 'border-emerald-700/60 bg-emerald-950/40 text-emerald-200'
            : current
              ? 'border-cyan-500/70 bg-cyan-950/60 text-cyan-100 ring-1 ring-cyan-500/30'
              : failedHere
                ? 'border-rose-700/60 bg-rose-950/40 text-rose-200'
                : 'border-slate-800 bg-slate-950/60 text-slate-500';
          return (
            <li
              key={stage}
              title={STAGE_LABELS[stage] ?? stage}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[10px] font-medium ${classes}`}
            >
              <span className="font-mono text-[9px] opacity-70">
                {index + 1}
              </span>
              <span>{STAGE_LABELS[stage] ?? stage}</span>
              {current && <Loader2 className="h-2.5 w-2.5 animate-spin" />}
              {done && <CheckCircle2 className="h-2.5 w-2.5" />}
            </li>
          );
        })}
      </ol>

      <div
        id="voter-alignment-agent-output"
        className="mt-4 rounded-lg border border-slate-800 bg-slate-950/60"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-3 py-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
              <Sparkles className="h-3.5 w-3.5 text-cyan-300" />
              Agent output
            </span>
            {displayedOutput ? (
              <>
                <span className="rounded border border-cyan-800/60 bg-cyan-950/40 px-1.5 py-0.5 font-mono text-[10px] text-cyan-200">
                  {STAGE_LABELS[displayedOutput.stage] ?? displayedOutput.stage}
                </span>
                <span className="font-mono text-[10px] text-slate-500">
                  completed {formatCompletedTime(displayedOutput.completed_at)}
                </span>
                {displayedOutput.duration_ms != null && (
                  <span className="font-mono text-[10px] text-slate-500">
                    · {formatDurationMs(displayedOutput.duration_ms)}
                  </span>
                )}
              </>
            ) : (
              <span className="font-mono text-[10px] text-slate-500">
                {job.status === 'pending'
                  ? 'queued'
                  : currentStage || 'waiting'}
              </span>
            )}
          </div>
          {outputs.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              <span
                className={`rounded-full border px-2 py-0.5 font-mono text-[10px] ${
                  followingLatest
                    ? 'border-emerald-800/50 bg-emerald-950/30 text-emerald-300'
                    : 'border-amber-800/60 bg-amber-950/30 text-amber-200'
                }`}
              >
                {followingLatest ? 'auto-follow latest' : 'pinned view'}
              </span>
              {!followingLatest && (
                <button
                  type="button"
                  onClick={() => setPinnedStage(null)}
                  className="rounded border border-cyan-800/60 bg-cyan-950/40 px-2 py-0.5 font-mono text-[10px] text-cyan-200 transition-colors hover:border-cyan-600/70 hover:text-white"
                >
                  Follow latest
                </button>
              )}
            </div>
          )}
        </div>

        {(outputs.length > 0 || active) && (
          <div className="flex flex-wrap items-center gap-1.5 border-b border-slate-800 bg-slate-900/30 px-3 py-2">
            <span className="mr-1 font-mono text-[10px] uppercase tracking-wider text-slate-500">
              Outcomes
            </span>
            {STAGE_ORDER.map((stage, index) => {
              const output = outputs.find((item) => item.stage === stage);
              const isSelected = displayedOutput?.stage === stage;
              const isLatest = latestOutput?.stage === stage;
              const isRunningStage =
                job.status === 'running' && currentStage === stage;
              if (!output) {
                return (
                  <span
                    key={stage}
                    title={`${STAGE_LABELS[stage] ?? stage} — waiting`}
                    className="inline-flex items-center gap-1 rounded border border-slate-800 bg-slate-950/40 px-1.5 py-0.5 font-mono text-[10px] text-slate-600"
                  >
                    <span>
                      {index + 1}. {shortStageLabel(stage)}
                    </span>
                    {isRunningStage ? (
                      <Loader2 className="h-2.5 w-2.5 animate-spin text-cyan-400" />
                    ) : (
                      <span className="text-[9px] opacity-70">waiting</span>
                    )}
                  </span>
                );
              }
              return (
                <button
                  key={stage}
                  type="button"
                  title={STAGE_LABELS[stage] ?? stage}
                  aria-pressed={isSelected}
                  onClick={() => selectStage(stage)}
                  className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[10px] transition-colors ${
                    isSelected
                      ? 'border-cyan-500/70 bg-cyan-950/60 text-cyan-100 ring-1 ring-cyan-500/30'
                      : 'border-slate-700 bg-slate-900/70 text-slate-300 hover:border-slate-500 hover:text-white'
                  }`}
                >
                  <span>
                    {index + 1}. {shortStageLabel(stage)}
                  </span>
                  {isLatest && (
                    <span className="rounded bg-emerald-900/70 px-1 text-[8px] uppercase tracking-wide text-emerald-200">
                      latest
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        )}
        {displayedOutput ? (
          <pre
            dir="auto"
            className="max-h-72 overflow-auto whitespace-pre-wrap break-words px-3 py-2.5 font-mono text-[11px] leading-relaxed text-slate-200"
          >
            {formatStageOutput(displayedOutput.output)}
          </pre>
        ) : (
          <p className="px-3 py-4 text-center text-[11px] text-slate-500">
            {job.status === 'failed'
              ? 'No agent output was captured before the failure.'
              : `Waiting for ${
                  STAGE_LABELS[currentStage] ?? (currentStage || 'the first agent')
                } to finish — its output will appear here automatically.`}
          </p>
        )}
      </div>

      {job.status === 'completed' && (
        <p className="mt-3 text-xs text-emerald-300/90">
          Questionnaire ready — answer the cards below, then compute your
          alignment metrics.
        </p>
      )}
      {job.status === 'pending' && (
        <p className="mt-3 text-xs text-slate-400">
          Queued — the Plurals pipeline runs one job at a time.
        </p>
      )}
    </section>
  );
}
