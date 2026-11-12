/** The source card behind a citation chip.
 *
 * Rendered through a portal to `document.body` and positioned from the
 * anchor's viewport rect, so the chat's scroll container cannot clip it.
 * The content is React text only — chunk text is untrusted ingest data and
 * is never interpreted as HTML. */
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import type { MemoryChunkView } from '../api';

const GUTTER = 8;
const WIDTH = 320;

interface Props {
  chunk: MemoryChunkView;
  anchor: DOMRect;
  /** Called for Escape, scroll or resize; the owner unmounts the popover. */
  onClose?: () => void;
}

export default function SourcePopover({ chunk, anchor, onClose }: Props) {
  const ref = useRef<HTMLDivElement | null>(null);
  const [position, setPosition] = useState<{ left: number; top: number } | null>(
    null,
  );

  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    const height = element.offsetHeight;
    const width = element.offsetWidth || WIDTH;
    let left = anchor.left;
    if (left + width > window.innerWidth - GUTTER) {
      left = window.innerWidth - GUTTER - width;
    }
    if (left < GUTTER) left = GUTTER;
    let top = anchor.top - height - GUTTER;
    if (top < GUTTER) top = anchor.bottom + GUTTER;
    if (top + height > window.innerHeight - GUTTER) {
      top = Math.max(GUTTER, window.innerHeight - GUTTER - height);
    }
    setPosition({ left, top });
  }, [anchor]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose?.();
    };
    const close = () => onClose?.();
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('scroll', close, true);
    window.addEventListener('resize', close);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('scroll', close, true);
      window.removeEventListener('resize', close);
    };
  }, [onClose]);

  const metadata = Object.entries(chunk.metadata ?? {});

  return createPortal(
    <div
      ref={ref}
      data-source-popover
      role="tooltip"
      style={{
        position: 'fixed',
        left: position?.left ?? GUTTER,
        top: position?.top ?? GUTTER,
        width: WIDTH,
        visibility: position ? 'visible' : 'hidden',
      }}
      className="z-50 rounded-lg border border-slate-700 bg-slate-900 p-3 shadow-xl shadow-black/40"
    >
      <div className="flex items-baseline justify-between gap-2">
        <span className="font-mono text-[11px] text-sky-300">
          [{chunk.chunk_id}]
        </span>
        <span className="shrink-0 text-[10px] text-slate-500">
          score {chunk.score.toFixed(3)}
        </span>
      </div>
      <div className="mt-1 text-xs font-medium text-slate-200">
        {chunk.topic}
      </div>
      <div className="mt-1 flex flex-wrap gap-1 text-[10px] text-slate-400">
        <span className="rounded-full border border-slate-700 px-1.5 py-0.5">
          {chunk.stance}
        </span>
        {metadata.map(([key, value]) => (
          <span
            key={key}
            className="rounded-full border border-slate-700 px-1.5 py-0.5"
          >
            {key}: {String(value)}
          </span>
        ))}
      </div>
      <div className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap break-words border-t border-slate-800 pt-2 text-xs leading-relaxed text-slate-300">
        {chunk.text}
      </div>
      <div className="mt-2 text-[10px] text-slate-500">
        Stored record · this turn&apos;s archive
      </div>
    </div>,
    document.body,
  );
}
