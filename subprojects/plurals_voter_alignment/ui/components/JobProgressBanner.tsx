import {
  AlertCircle,
  CheckCircle2,
  Clock,
  Loader2,
  RefreshCw,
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
