/** One assistant reply with its citations and its memory trace.
 *
 * The bubble owns the "click a citation, reopen the trace cell and scroll
 * its record into view" signal locally: the cell is a native `<details>`,
 * so opening it is a DOM attribute on an element this component already
 * owns — no state has to be lifted to the overlay. */
import { useRef } from 'react';
import { AlertCircle } from 'lucide-react';
import type { CanvasChatMessage, MemoryChunkView } from '../api';
import { citationReport } from '../citations';
import CitedText from './CitedText';
import MemoryTraceCell from './MemoryTraceCell';

interface Props {
  message: CanvasChatMessage;
  sources: Map<string, MemoryChunkView>;
  isStreaming?: boolean;
}

export default function CitedChatBubble({
  message,
  sources,
  isStreaming,
}: Props) {
  const cellRef = useRef<HTMLDivElement | null>(null);

  const revealChunk = (id: string) => {
    const container = cellRef.current;
    if (!container) return;
    const cell = container.querySelector<HTMLDetailsElement>(
      'details[data-memory-cell]',
    );
    if (cell) cell.open = true;
    const rows = container.querySelectorAll<HTMLElement>(
      '[data-trace-chunk-id]',
    );
    for (const row of rows) {
      if (row.dataset.traceChunkId === id) {
        row.scrollIntoView({ block: 'nearest' });
        break;
      }
    }
  };

  const { missing } = message.content
    ? citationReport(message.content, sources)
    : { missing: 0 };

  return (
    <>
      {message.content ? (
        <CitedText
          text={message.content}
          sources={sources}
          onCitationClick={revealChunk}
        />
      ) : null}
      {missing > 0 ? (
        <div className="mt-1 text-[10px] text-amber-400/80">
          {missing} citation{missing === 1 ? '' : 's'} not found in this
          turn&apos;s records.
        </div>
      ) : null}
      {message.error ? (
        <div className="mt-1 flex items-start gap-1.5 text-[11px] text-amber-300">
          <AlertCircle className="mt-0.5 h-3 w-3 shrink-0" />
          <span>{message.error}</span>
        </div>
      ) : null}
      {message.memory?.length || isStreaming ? (
        <div ref={cellRef}>
          <MemoryTraceCell
            traces={message.memory ?? []}
            isStreaming={isStreaming}
          />
        </div>
      ) : null}
    </>
  );
}
