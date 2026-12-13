/** One experiment turn, quoted and cited.
 *
 * Shared by the live Turns tab, the log browser's Sources view and the
 * report viewer. The citation chips are drawn only from this turn's own
 * memory traces, so an id the model invented stays literal text. A turn
 * recorded before memory traces existed renders its text without chips and
 * without a cell — an old payload is never a crash. */
import { useMemo } from 'react';
import type {
  DeepThoughtTrace,
  ExperimentCallMetrics,
  MemoryChunkView,
  MemorySearchTrace,
} from '../api';
import CitedText from './CitedText';
import DeepThoughtTraceCell from './DeepThoughtTraceCell';
import MemoryTraceCell from './MemoryTraceCell';

interface Props {
  phase:
    | 'consideration'
    | 'statement'
    | 'reaction'
    | 'seed_reaction';
  index: number;
  label: string;
  target?: string | null;
  text: string;
  /** Traces recorded with this turn; absent on runs that predate them. */
  memory?: MemorySearchTrace[];
  metrics?: ExperimentCallMetrics | null;
  /** The turn's private System-2 trace, when the run recorded one. */
  deepThought?: Partial<DeepThoughtTrace> | null;
}

/** Every record any trace of this turn returned, keyed by chunk id. */
function sourcesFromMemory(
  memory: MemorySearchTrace[]
): Map<string, MemoryChunkView> {
  const sources = new Map<string, MemoryChunkView>();
  for (const trace of memory) {
    for (const chunk of trace.chunks ?? []) {
      if (!sources.has(chunk.chunk_id)) sources.set(chunk.chunk_id, chunk);
    }
  }
  return sources;
}

function phaseName(phase: Props['phase']): string {
  if (phase === 'consideration') return 'Phase A · consideration';
  if (phase === 'reaction') return 'Network reaction';
  if (phase === 'seed_reaction') return 'Seed reaction';
  return 'Phase B · statement';
}

function metricsLine(metrics: ExperimentCallMetrics): string {
  const parts = [
    metrics.model,
    `${metrics.ms} ms`,
    `${metrics.prompt_chars}→${metrics.completion_chars} chars`,
  ];
  if (metrics.total_tokens !== null) {
    parts.push(`${metrics.total_tokens} tokens`);
  }
  if (metrics.attempts > 1) parts.push(`${metrics.attempts} attempts`);
  if (metrics.truncated) parts.push('truncated');
  return parts.join(' · ');
}

export default function ExperimentTurnCard({
  phase,
  index,
  label,
  target,
  text,
  memory = [],
  metrics = null,
  deepThought = null,
}: Props) {
  const sources = useMemo(() => sourcesFromMemory(memory), [memory]);
  return (
    <article
      data-experiment-turn={phase}
      data-agent-id={label}
      className="rounded-lg border border-slate-800 bg-slate-950/80 p-3"
    >
      <header className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5 text-[11px]">
        <span className="font-mono text-amber-300">{phaseName(phase)}</span>
        <span className="font-semibold text-slate-200">{label}</span>
        {target ? (
          <>
            <span className="text-slate-500">→</span>
            <span className="text-slate-300">{target}</span>
          </>
        ) : null}
        <span className="ml-auto font-mono text-slate-500">#{index}</span>
      </header>
      <blockquote className="mt-2 whitespace-pre-wrap break-words border-l-2 border-slate-700 pl-3 text-[12px] leading-relaxed text-slate-200">
        <CitedText text={text} sources={sources} />
      </blockquote>
      {deepThought?.reasoning_text ? (
        <DeepThoughtTraceCell trace={deepThought} compact />
      ) : null}
      {memory.length > 0 ? <MemoryTraceCell traces={memory} /> : null}
      {metrics ? (
        <p className="mt-1 font-mono text-[10px] text-slate-500">
          {metricsLine(metrics)}
        </p>
      ) : null}
    </article>
  );
}
