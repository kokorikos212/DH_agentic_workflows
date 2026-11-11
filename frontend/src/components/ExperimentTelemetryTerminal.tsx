import { useEffect, useRef } from 'react';
import { Square } from 'lucide-react';
import type { ExperimentFinal } from '../api';

interface Props {
  text: string;
  status: 'idle' | 'running' | 'complete' | 'cancelled' | 'failed';
  /** e.g. "Phase A · 2/3" */
  progress: string;
  logPath: string;
  final: ExperimentFinal | null;
  onStop: () => void;
}

const DOT: Record<Props['status'], string> = {
  idle: 'bg-slate-500',
  running: 'bg-emerald-400 animate-pulse',
  complete: 'bg-sky-400',
  cancelled: 'bg-amber-400',
  failed: 'bg-red-400',
};

const LABEL: Record<Props['status'], string> = {
  idle: 'Idle',
  running: 'Running',
  complete: 'Complete',
  cancelled: 'Cancelled',
  failed: 'Failed',
};

/** The telemetry terminal: exactly the Markdown the runner appends to the log.
 *
 * The parent concatenates every `append` event in arrival order, so the
 * `<pre>` is byte-for-byte the log file (fresh log, one run) and can be
 * compared against it. */
export default function ExperimentTelemetryTerminal({
  text,
  status,
  progress,
  logPath,
  final,
  onStop,
}: Props) {
  const preRef = useRef<HTMLPreElement | null>(null);
  const stickRef = useRef(true);

  useEffect(() => {
    const node = preRef.current;
    if (node && stickRef.current) {
      node.scrollTop = node.scrollHeight;
    }
  }, [text]);

  if (status === 'idle') return null;

  return (
    <section
      id="experiment-terminal"
      className="flex min-h-0 flex-1 flex-col overflow-hidden rounded-lg border border-slate-800 bg-slate-950"
    >
      <header className="flex flex-wrap items-center gap-2 border-b border-slate-800 bg-slate-900/70 px-3 py-2">
        <span className={`h-2 w-2 rounded-full ${DOT[status]}`} />
        <span
          id="experiment-terminal-status"
          data-status={status}
          className="text-[11px] font-semibold uppercase tracking-wide text-slate-200"
        >
          {LABEL[status]}
        </span>
        <span className="text-[11px] text-slate-400">{progress}</span>
        {logPath && (
          <code
            id="experiment-log-path"
            title={logPath}
            className="ml-auto max-w-[46%] truncate rounded bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-slate-300"
          >
            {logPath}
          </code>
        )}
        {status === 'running' && (
          <button
            type="button"
            id="experiment-stop"
            onClick={onStop}
            className="flex items-center gap-1 rounded-md border border-red-500/40 bg-red-500/10 px-2 py-1 text-[10px] font-semibold text-red-200 transition-colors hover:bg-red-500/20 cursor-pointer"
          >
            <Square className="h-3 w-3" />
            Stop
          </button>
        )}
      </header>

      <pre
        id="experiment-terminal-output"
        ref={preRef}
        onScroll={() => {
          const node = preRef.current;
          if (!node) return;
          stickRef.current =
            node.scrollHeight - node.scrollTop - node.clientHeight < 24;
        }}
        className="min-h-0 flex-1 overflow-auto whitespace-pre-wrap break-words p-3 font-mono text-[11px] leading-relaxed text-slate-200"
      >
        {text}
      </pre>

      <footer className="border-t border-slate-800 bg-slate-900/70 px-3 py-1.5">
        <p className="text-[10px] text-slate-500">
          This is the exact text appended to the log file.
        </p>
        {final?.metrics && (
          <p className="text-[10px] text-slate-400">
            {final.metrics.calls} calls · {final.metrics.ms} ms ·{' '}
            {final.metrics.total_tokens ?? '—'} tokens
          </p>
        )}
      </footer>
    </section>
  );
}
