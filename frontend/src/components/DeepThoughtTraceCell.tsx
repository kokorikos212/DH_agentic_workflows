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

/** Repair traces saved by the old streaming collector.
 *
 * That collector joined every token delta with a newline, so a saved trace
 * reads "The\n user is\n asking" or even "Kyriak\nos".  The backend now
 * joins deltas verbatim; this display-side repair keeps old conversation
 * logs readable.  Genuine paragraph breaks are preserved, and the heuristic
 * only fires for the pathological short-line pattern.
 */
function joinBrokenLines(paragraph: string): string {
  const lines = paragraph.split('\n');
  let text = lines[0] ?? '';
  for (const line of lines.slice(1)) {
    if (!line) continue;
    const previous = text.slice(-1);
    const next = line.charAt(0);
    // A delta that starts with a space already carries its separator; two
    // alphanumeric neighbours are a word split ("Kyriak" + "os").
    if (/[-*]/.test(next) && /[.:;!?]/.test(previous)) {
      text += `\n${line}`;
    } else if (/\s/.test(next) || /[.,;:!?)\]»”’\-'’/\\*_]/.test(next)) {
      text += line;
    } else if (/[\p{L}\p{N}*_/\\]/u.test(previous) &&
               /[\p{L}\p{N}]/u.test(next)) {
      text += line;
    } else {
      text += ` ${line}`;
    }
  }
  return text.replace(/[ \t]{2,}/g, ' ').trim();
}

export function readableReasoning(text: string): string {
  const normalized = text.replace(/\r\n/g, '\n').trim();
  if (!normalized) return '';
  const lines = normalized.split('\n');
  const newlines = (normalized.match(/\n/g) ?? []).length;
  const averageLine = normalized.length / Math.max(1, lines.length);
  let wordSplits = 0;
  for (let index = 0; index < normalized.length; index += 1) {
    if (normalized[index] !== '\n') continue;
    if (normalized[index - 1] === '\n' || normalized[index + 1] === '\n') {
      continue;
    }
    const previous = normalized[index - 1] ?? '';
    const next = normalized[index + 1] ?? '';
    if (/[\p{L}\p{N}]/u.test(previous) &&
        /[\p{L}\p{N}]/u.test(next)) {
      wordSplits += 1;
    }
  }
  const looksTokenSplit = averageLine < 16 ||
    (newlines > 0 && wordSplits / newlines > 0.2);
  if (newlines < 8 || !looksTokenSplit) return normalized;
  return normalized
    .split(/\n{2,}/)
    .map(joinBrokenLines)
    .filter(Boolean)
    .join('\n\n');
}

export default function DeepThoughtTraceCell({
  trace,
  compact = false,
}: {
  trace?: Partial<DeepThoughtTrace> | null;
  compact?: boolean;
}) {
  const reasoning = readableReasoning(trace?.reasoning_text ?? '');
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
