/** The retrieval trace attached to a reply.
 *
 * Modelled on the support agent's Thought & Telemetry cell: a collapsed
 * summary that says what the turn's memory did, then one expandable row per
 * trace with the decision, the counts, and every candidate record. The
 * summary counts a search only when the gate actually queried the store
 * (`retrieved`, `low-relevance`, `no-relevant-memory`) or a tool call ran; a
 * gate that never searched is never reported as a search. */
import { ChevronDown, Database } from 'lucide-react';
import type { MemoryChunkView, MemorySearchTrace } from '../api';

/** Reasons that mean the embedding model ran and the store was queried. */
const SEARCH_REASONS = new Set([
  'retrieved',
  'low-relevance',
  'no-relevant-memory',
]);

/** Counts shared by the per-reply cell and the session telemetry dock. */
export function memoryTraceCounts(
  traces: MemorySearchTrace[],
): { searches: number; records: number } {
  let searches = 0;
  let records = 0;
  for (const trace of traces) {
    if (trace.via === 'tool' || SEARCH_REASONS.has(trace.reason)) {
      searches += 1;
    }
    records += trace.chunks.length;
  }
  return { searches, records };
}

function searchesLabel(count: number): string {
  return count === 1 ? '1 search' : `${count} searches`;
}

function recordsLabel(count: number): string {
  return count === 1 ? '1 record' : `${count} records`;
}

/** One line for the collapsed cell, exactly as spec §10.4 defines it. */
export function memoryTraceSummary(
  traces: MemorySearchTrace[],
  isStreaming = false,
): string {
  if (traces.length === 0) {
    return isStreaming ? 'Memory · searching…' : 'Memory · off';
  }
  const { searches, records } = memoryTraceCounts(traces);
  if (searches === 0) {
    if (traces.some((trace) => trace.reason === 'disabled')) {
      return 'Memory · off';
    }
    if (traces.some((trace) => trace.reason === 'low-token-capital')) {
      return 'Memory · low token capital · no search';
    }
    if (
      traces.some(
        (trace) => trace.reason === 'no-memory' && trace.memory_count === 0,
      )
    ) {
      return 'Memory · no archive connected';
    }
    const automatic = traces.find((trace) => trace.via === 'automatic');
    if (automatic?.error) return 'Memory · retrieval failed';
  }
  if (records > 0) {
    return `Memory · ${searchesLabel(searches)} · ${recordsLabel(records)}`;
  }
  return `Memory · ${searchesLabel(searches)} · 0 matched`;
}

function badgeClass(via: MemorySearchTrace['via']): string {
  return via === 'tool'
    ? 'rounded border border-emerald-700/60 bg-emerald-500/10 px-1 font-mono text-[9px] uppercase text-emerald-300'
    : 'rounded border border-sky-700/60 bg-sky-500/10 px-1 font-mono text-[9px] uppercase text-sky-300';
}

function ChunkRow({
  chunk,
  onCitationClick,
}: {
  chunk: MemoryChunkView;
  onCitationClick?: (id: string) => void;
}) {
  return (
    <li
      data-trace-chunk-id={chunk.chunk_id}
      className="rounded border border-slate-800 bg-slate-900/60 px-2 py-1"
    >
      <details className="group/chunk">
        <summary className="flex cursor-pointer list-none items-center gap-2 text-[10px]">
          <span className="shrink-0 font-mono text-sky-300">
            [{chunk.chunk_id}]
          </span>
          <span className="min-w-0 flex-1 truncate text-slate-300">
            {chunk.topic}
          </span>
          <span className="shrink-0 font-mono text-slate-500">
            {chunk.score.toFixed(3)}
          </span>
          <ChevronDown
            size={10}
            className="shrink-0 text-slate-500 transition-transform group-open/chunk:rotate-180"
          />
        </summary>
        <div className="mt-1 whitespace-pre-wrap break-words border-t border-slate-800 pt-1 text-[11px] leading-relaxed text-slate-400">
          {chunk.text}
        </div>
      </details>
      {onCitationClick ? (
        <button
          type="button"
          className="mt-1 text-[9px] text-slate-500 hover:text-sky-300"
          onClick={() => onCitationClick(chunk.chunk_id)}
        >
          reveal in reply
        </button>
      ) : null}
    </li>
  );
}

/** The expanded body of a trace cell; also used by the telemetry dock. */
export function MemoryTraceRows({
  traces,
  onCitationClick,
}: {
  traces: MemorySearchTrace[];
  onCitationClick?: (id: string) => void;
}) {
  if (traces.length === 0) {
    return (
      <p className="px-1 py-0.5 text-[10px] text-slate-500">
        No memory decisions were recorded for this turn.
      </p>
    );
  }
  return (
    <div className="space-y-1.5">
      {traces.map((trace, index) => {
        if (trace.reason === 'disabled' || trace.reason === 'no-query') {
          return (
            <div
              key={index}
              data-trace-row
              className="flex items-start gap-2 rounded border border-slate-800 bg-slate-950/60 px-2 py-1 text-[10px] text-slate-400"
            >
              <span className={badgeClass(trace.via)}>{trace.via}</span>
              <span>
                {trace.reason === 'disabled'
                  ? 'Memory retrieval is disabled for this turn.'
                  : 'No retrieval query was available on this turn.'}
              </span>
            </div>
          );
        }
        // A flow-control turn (`continue`, `συνέχισε`…) searches with the
        // question it inherited. Show that question, not the steering word,
        // while keeping the raw command in the tooltip and an explicit chip.
        const inherited = Boolean(
          trace.query_inherited && trace.effective_query,
        );
        const shownQuery = inherited
          ? (trace.effective_query as string)
          : trace.query;
        return (
          <div
            key={index}
            data-trace-row
            className="rounded border border-slate-800 bg-slate-950/60 px-2 py-1.5"
          >
            <div className="flex items-start gap-2">
              <span className={badgeClass(trace.via)}>{trace.via}</span>
              <span
                className="min-w-0 flex-1 break-words text-[11px] text-slate-200"
                title={
                  inherited
                    ? `Inherited from flow control: ${trace.query}`
                    : trace.query
                }
              >
                {shownQuery || '(no query)'}
              </span>
              {inherited ? (
                <span
                  data-trace-inherited
                  className="shrink-0 rounded border border-violet-700/60 bg-violet-500/10 px-1 font-mono text-[9px] uppercase text-violet-300"
                  title={`Flow-control command “${trace.query}” inherited the previous question`}
                >
                  inherited
                </span>
              ) : null}
              <span className="shrink-0 font-mono text-[10px] text-slate-400">
                {trace.reason}
              </span>
            </div>
            <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 text-[10px] text-slate-500">
              <span>
                {trace.memory_count ?? 'not counted'} records available
              </span>
              <span>{trace.elapsed_ms} ms</span>
              <span>token capital {trace.token_capital ?? 'unknown'}</span>
            </div>
            {trace.reason === 'low-relevance' ? (
              <p className="mt-1 text-[10px] text-amber-400/80">
                Records scored below the 0.30 relevance floor.
              </p>
            ) : null}
            {trace.reason === 'low-token-capital' ? (
              <p className="mt-1 text-[10px] text-amber-400/80">
                The turn had no room to retrieve this time.
              </p>
            ) : null}
            {trace.error ? (
              <p className="mt-1 break-words text-[10px] text-rose-400">
                {trace.error}
              </p>
            ) : null}
            {trace.chunks.length > 0 ? (
              <ul className="mt-1.5 space-y-1">
                {trace.chunks.map((chunk) => (
                  <ChunkRow
                    key={chunk.chunk_id}
                    chunk={chunk}
                    onCitationClick={onCitationClick}
                  />
                ))}
              </ul>
            ) : null}
          </div>
        );
      })}
    </div>
  );
}

export default function MemoryTraceCell({
  traces,
  isStreaming,
}: {
  traces: MemorySearchTrace[];
  isStreaming?: boolean;
}) {
  const summary = memoryTraceSummary(traces, isStreaming);
  return (
    <details
      data-memory-cell
      className="group mt-1.5 rounded border border-slate-800/80 bg-slate-950/40"
    >
      <summary
        data-memory-summary
        className="flex cursor-pointer list-none items-center gap-1.5 px-2 py-1 text-[10px] text-slate-400 hover:text-slate-200"
      >
        <Database
          size={11}
          className={traces.length === 0 && isStreaming ? 'animate-pulse' : ''}
        />
        <span>{summary}</span>
        <ChevronDown
          size={11}
          className="ml-auto transition-transform group-open:rotate-180"
        />
      </summary>
      <div className="border-t border-slate-800/80 px-2 py-1.5">
        <MemoryTraceRows traces={traces} />
      </div>
    </details>
  );
}
