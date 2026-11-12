/** Session-level memory telemetry for the interrogation panel.
 *
 * A collapsed dock under the transcript that aggregates every trace the
 * agent's current conversation produced — caller bubbles and peer cards
 * alike — with the same rows the per-reply cell shows. Stateless: the
 * overlay hands it the client-side `memory` arrays it already holds. */
import { ChevronRight, Database } from 'lucide-react';
import type { MemorySearchTrace } from '../api';
import { MemoryTraceRows, memoryTraceCounts } from './MemoryTraceCell';

export default function MemoryTelemetryDock({
  traces,
  isStreaming,
}: {
  traces: MemorySearchTrace[];
  isStreaming?: boolean;
}) {
  const { searches, records } = memoryTraceCounts(traces);
  const searchWord = searches === 1 ? 'search' : 'searches';
  const recordWord = records === 1 ? 'record' : 'records';
  return (
    <details data-memory-dock className="group border-t border-slate-800/80">
      <summary className="flex cursor-pointer select-none list-none items-center gap-1.5 px-3 py-1.5 font-mono text-[10px] text-slate-500 hover:text-slate-300">
        <ChevronRight className="h-3 w-3 transition-transform group-open:rotate-90" />
        <Database className="h-3 w-3" />
        <span className="uppercase tracking-wide">Memory telemetry</span>
        <span className="text-slate-600">·</span>
        {traces.length === 0 ? (
          <span>no searches yet</span>
        ) : (
          <>
            <span>{searches} {searchWord}</span>
            <span className="text-slate-600">·</span>
            <span>{records} {recordWord}</span>
            {isStreaming ? (
              <span className="animate-pulse text-sky-400">searching…</span>
            ) : null}
          </>
        )}
      </summary>
      <div className="max-h-64 overflow-auto border-t border-slate-800/60 bg-slate-950 px-3 py-2">
        <MemoryTraceRows traces={traces} />
      </div>
    </details>
  );
}
