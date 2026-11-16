/** Agent text with citation chips.
 *
 * Only an id that this turn's traces actually returned becomes a chip; any
 * other `[id]` stays literal characters, so a model-invented citation is
 * visibly not a source. The renderer is stateless, which is what makes it
 * safe mid-stream: a citation split across two deltas is plain text until
 * its closing `]` arrives. The parent supplies `whitespace-pre-wrap`. */
import { useEffect, useRef, useState } from 'react';
import type { MemoryChunkView } from '../api';
import { parseCitations } from '../citations';
import SourcePopover from './SourcePopover';

interface Props {
  text: string;
  sources: Map<string, MemoryChunkView>;
  /** A chip was clicked: the owning trace cell can reveal the record. */
  onCitationClick?: (id: string) => void;
}

interface OpenCitation {
  id: string;
  rect: DOMRect;
}

export default function CitedText({ text, sources, onCitationClick }: Props) {
  const [open, setOpen] = useState<OpenCitation | null>(null);
  const closeTimerRef = useRef<number | null>(null);

  // The popover is a portal, so moving from the chip into it leaves the
  // chip's subtree. A short grace period lets the pointer cross the gap;
  // the popover's own enter cancels the close.
  const cancelClose = () => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  };

  const scheduleClose = () => {
    cancelClose();
    closeTimerRef.current = window.setTimeout(() => {
      closeTimerRef.current = null;
      setOpen(null);
    }, 160);
  };

  useEffect(() => () => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
    }
  }, []);

  const show = (id: string, element: HTMLElement) => {
    cancelClose();
    setOpen({ id, rect: element.getBoundingClientRect() });
  };

  const segments = parseCitations(text);
  const active = open ? sources.get(open.id) : undefined;

  return (
    <>
      {segments.map((segment, index) => {
        const chunk =
          segment.id !== undefined ? sources.get(segment.id) : undefined;
        if (segment.id === undefined || chunk === undefined) {
          return <span key={index}>{segment.text}</span>;
        }
        const id = segment.id;
        return (
          <button
            key={index}
            type="button"
            data-citation-id={id}
            aria-label={`Source ${id}: ${chunk.topic}`}
            className="inline cursor-pointer rounded px-0.5 font-mono text-[0.95em] text-sky-300 underline decoration-dotted decoration-sky-500/60 underline-offset-2 hover:bg-sky-500/10 focus:outline-none focus:ring-1 focus:ring-sky-400"
            onMouseEnter={(event) => show(id, event.currentTarget)}
            onMouseLeave={scheduleClose}
            onFocus={(event) => show(id, event.currentTarget)}
            onBlur={scheduleClose}
            onClick={(event) => {
              if (open?.id === id) {
                cancelClose();
                setOpen(null);
              } else {
                show(id, event.currentTarget);
              }
              onCitationClick?.(id);
            }}
          >
            [{id}]
          </button>
        );
      })}
      {open && active ? (
        <SourcePopover
          chunk={active}
          anchor={open.rect}
          onClose={() => {
            cancelClose();
            setOpen(null);
          }}
          onPointerEnter={cancelClose}
          onPointerLeave={scheduleClose}
        />
      ) : null}
    </>
  );
}
