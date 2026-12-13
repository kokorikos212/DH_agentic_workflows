/** The collapsed slow-System-2 trace beneath one agent turn.
 *
 * The spoken reply stays clean; this accordion is the audit surface. It is
 * deliberately collapsed by default so a transcript reads as dialogue, and
 * expanded on demand by a researcher inspecting the draft/audit/revise trace.
 */
import { Brain, ChevronDown } from 'lucide-react';
import type { DeepThoughtTrace } from '../api';

function tokensLabel(tokens: number | undefined): string {
  if (!tokens) return 'no trace';
  return tokens === 1 ? '1 token' : `${tokens} tokens`;
}

export default function DeepThoughtTraceCell({
  trace,
  compact = false,
}: {
  trace?: Partial<DeepThoughtTrace> | null;
  compact?: boolean;
}) {
  const reasoning = (trace?.reasoning_text ?? '').trim();
  if (!reasoning) return null;
  const mode = trace?.mode || 'SYSTEM_2';
  return (
    <details
      data-deep-thought-trace
      className={`group mt-1.5 rounded border border-violet-900/50 bg-violet-950/20 ${
        compact ? 'text-[9px]' : 'text-[10px]'
      }`}
    >
      <summary className="flex cursor-pointer list-none items-center gap-1.5 px-2 py-1 text-violet-300/90 hover:text-violet-200">
        <Brain size={11} className="shrink-0" />
        <span>
          DeepThought ({mode} · {tokensLabel(trace?.reasoning_tokens)})
        </span>
        {trace?.self_critique_applied ? (
          <span className="rounded border border-violet-700/60 bg-violet-500/10 px-1 font-mono text-[8px] uppercase text-violet-300">
            self-critique
          </span>
        ) : null}
        <ChevronDown
          size={11}
          className="ml-auto shrink-0 transition-transform group-open:rotate-180"
        />
      </summary>
      <div className="max-h-72 overflow-auto whitespace-pre-wrap break-words border-t border-violet-900/40 px-2 py-1.5 font-mono leading-relaxed text-slate-400">
        {reasoning}
      </div>
    </details>
  );
}
