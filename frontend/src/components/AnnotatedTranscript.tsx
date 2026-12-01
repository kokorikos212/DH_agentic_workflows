import {
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import { Map as MapIcon } from 'lucide-react';

import type { NlpEntityLabel, NlpEntitySpan } from '../api';
import { entityTopPercent, viewportLens } from './nlpFormat';

export type EntityFilter = 'ALL' | NlpEntityLabel;

const FILTER_ORDER: EntityFilter[] = ['ALL', 'PER', 'ORG', 'LOC', 'LAW', 'NUM'];

const TICK_TONE: Record<NlpEntityLabel, string> = {
  PER: 'bg-cyan-400',
  ORG: 'bg-violet-400',
  LOC: 'bg-emerald-400',
  LAW: 'bg-amber-400',
  NUM: 'bg-rose-400',
};

interface AnnotatedTranscriptProps {
  speechId: string;
  text: string;
  html: string;
  entities: NlpEntitySpan[];
  /** Controlled entity-type filter (the parent also renders a strip). */
  filter?: EntityFilter;
  onFilterChange?: (filter: EntityFilter) => void;
  /** Fill the parent pane instead of using the compact max-height. */
  fillHeight?: boolean;
}

interface LensState {
  top: number;
  height: number;
}

/** Annotated speech viewport with a colour-coded entity minimap.
 *
 * Character offsets from the bundle are the source of truth for both the
 * inline marks and the minimap ticks, so scrolling and jumping stay aligned
 * with the server-rendered annotation even after a split-pane resize.
 */
function AnnotatedTranscript({
  speechId,
  text,
  html,
  entities,
  filter,
  onFilterChange,
  fillHeight = false,
}: AnnotatedTranscriptProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const trackRef = useRef<HTMLDivElement | null>(null);
  const frameRef = useRef<number | null>(null);
  const draggingRef = useRef(false);
  const flashTimerRef = useRef<number | null>(null);
  const entityCursorRef = useRef<number | null>(null);
  // Layout geometry is refreshed only by ResizeObserver/window resize, never
  // read inside scroll or pointermove (which would force synchronous reflow).
  const scrollMetricsRef = useRef({ scrollHeight: 1, clientHeight: 1 });
  const trackMetricsRef = useRef({ top: 0, height: 1 });

  const [localFilter, setLocalFilter] = useState<EntityFilter>('ALL');
  const activeFilter = filter ?? localFilter;
  const updateFilter = onFilterChange ?? setLocalFilter;
  const [lens, setLens] = useState<LensState>({ top: 0, height: 100 });
  const [hovered, setHovered] = useState<NlpEntitySpan | null>(null);

  const orderedEntities = useMemo(
    () => [...entities].sort((a, b) => a.start - b.start || a.end - b.end),
    [entities],
  );
  const visibleEntities = useMemo(
    () => orderedEntities.filter(entity => (
      activeFilter === 'ALL' || entity.label === activeFilter
    )),
    [activeFilter, orderedEntities],
  );
  const filterCounts = useMemo(() => {
    const counts: Record<EntityFilter, number> = {
      ALL: orderedEntities.length,
      PER: 0,
      ORG: 0,
      LOC: 0,
      LAW: 0,
      NUM: 0,
    };
    for (const entity of orderedEntities) {
      counts[entity.label] += 1;
    }
    return counts;
  }, [orderedEntities]);

  const updateLens = useCallback(() => {
    const node = scrollRef.current;
    if (!node) return;
    const { scrollHeight, clientHeight } = scrollMetricsRef.current;
    setLens(viewportLens(node.scrollTop, scrollHeight, clientHeight));
  }, []);

  const updateGeometry = useCallback(() => {
    const node = scrollRef.current;
    if (node) {
      scrollMetricsRef.current = {
        scrollHeight: Math.max(node.scrollHeight, 1),
        clientHeight: Math.max(node.clientHeight, 1),
      };
    }
    const track = trackRef.current;
    if (track) {
      const rect = track.getBoundingClientRect();
      trackMetricsRef.current = {
        top: rect.top,
        height: Math.max(rect.height, 1),
      };
    }
    updateLens();
  }, [updateLens]);

  const scheduleLens = useCallback(() => {
    if (frameRef.current !== null) return;
    frameRef.current = window.requestAnimationFrame(() => {
      frameRef.current = null;
      updateLens();
    });
  }, [updateLens]);

  useEffect(() => {
    const node = scrollRef.current;
    if (!node) return;
    node.scrollTop = 0;
    entityCursorRef.current = null;
    updateFilter('ALL');
    updateGeometry();
    const observer = new ResizeObserver(updateGeometry);
    observer.observe(node);
    if (trackRef.current) observer.observe(trackRef.current);
    window.addEventListener('resize', updateGeometry);
    return () => {
      observer.disconnect();
      window.removeEventListener('resize', updateGeometry);
      if (frameRef.current !== null) {
        window.cancelAnimationFrame(frameRef.current);
        frameRef.current = null;
      }
    };
  }, [speechId, orderedEntities.length, updateGeometry, updateFilter]);

  useEffect(() => {
    entityCursorRef.current = null;
  }, [activeFilter]);

  const scrollToFraction = useCallback((fraction: number, smooth = false) => {
    const node = scrollRef.current;
    if (!node) return;
    const { scrollHeight, clientHeight } = scrollMetricsRef.current;
    const maxScroll = Math.max(0, scrollHeight - clientHeight);
    const target = Math.max(
      0,
      Math.min(maxScroll, fraction * scrollHeight - clientHeight / 2),
    );
    node.scrollTo({ top: target, behavior: smooth ? 'smooth' : 'auto' });
  }, []);

  const fractionFromPointer = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    const { top, height } = trackMetricsRef.current;
    return Math.max(0, Math.min(1, (event.clientY - top) / height));
  }, []);

  const beginScrub = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    draggingRef.current = true;
    event.currentTarget.setPointerCapture(event.pointerId);
    // One geometry refresh at pointerdown is cheap; pointermove uses the
    // cached track rect.
    const rect = event.currentTarget.getBoundingClientRect();
    trackMetricsRef.current = { top: rect.top, height: Math.max(rect.height, 1) };
    scrollToFraction(fractionFromPointer(event), true);
  }, [fractionFromPointer, scrollToFraction]);

  const moveScrub = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    event.preventDefault();
    scrollToFraction(fractionFromPointer(event));
  }, [fractionFromPointer, scrollToFraction]);

  const endScrub = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    draggingRef.current = false;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  }, []);

  const jumpToEntity = useCallback((direction: 1 | -1) => {
    if (!visibleEntities.length) return;
    const node = scrollRef.current;
    if (!node) return;
    const { scrollHeight } = scrollMetricsRef.current;
    const centerChar = Math.round(
      (node.scrollTop / Math.max(scrollHeight, 1)) * text.length,
    );
    const cursor = entityCursorRef.current;
    let next: NlpEntitySpan | undefined;
    if (direction > 0) {
      next = visibleEntities.find(entity => (
        cursor === null
          ? entity.start >= centerChar
          : entity.start > cursor
      ));
      if (!next) next = visibleEntities[0];
    } else {
      const before = visibleEntities.filter(entity => (
        cursor === null
          ? entity.start < centerChar
          : entity.start < cursor
      ));
      next = before[before.length - 1] ?? visibleEntities[visibleEntities.length - 1];
    }
    if (!next) return;
    entityCursorRef.current = next.start;
    const mark = node.querySelector<HTMLElement>(
      `[data-start="${next.start}"]`,
    );
    if (mark) {
      mark.scrollIntoView({ block: 'center', behavior: 'smooth' });
      mark.classList.remove('nlp-entity-flash');
      // Restart the flash animation if the same mark is visited twice.
      void mark.offsetWidth;
      mark.classList.add('nlp-entity-flash');
      if (flashTimerRef.current !== null) {
        window.clearTimeout(flashTimerRef.current);
      }
      flashTimerRef.current = window.setTimeout(() => {
        mark.classList.remove('nlp-entity-flash');
        flashTimerRef.current = null;
      }, 900);
    } else {
      scrollToFraction(next.start / Math.max(text.length, 1), true);
    }
  }, [scrollToFraction, text.length, visibleEntities]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== '[' && event.key !== ']') return;
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      const target = event.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase() ?? '';
      if (tag === 'input' || tag === 'textarea' || tag === 'select'
          || target?.isContentEditable) {
        return;
      }
      event.preventDefault();
      jumpToEntity(event.key === ']' ? 1 : -1);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      if (flashTimerRef.current !== null) {
        window.clearTimeout(flashTimerRef.current);
        flashTimerRef.current = null;
      }
    };
  }, [jumpToEntity]);

  const hoverTop = hovered
    ? Math.min(97, entityTopPercent(hovered.start, text.length))
    : 0;

  return (
    <div className={fillHeight ? 'flex h-full min-h-0 min-w-0 flex-col' : 'min-w-0'}>
      {orderedEntities.length > 0 && (
        <div className="flex flex-wrap items-center gap-1 border-b border-slate-800/70 px-2 py-1.5">
          <span className="mr-1 inline-flex items-center gap-1 font-mono text-[8px] uppercase tracking-wide text-slate-500">
            <MapIcon className="h-2.5 w-2.5" />
            Type
          </span>
          {FILTER_ORDER.map(item => {
            const active = activeFilter === item;
            const count = filterCounts[item];
            return (
              <button
                key={item}
                type="button"
                onClick={() => updateFilter(item)}
                className={`rounded-full border px-1.5 py-0.5 font-mono text-[8px] transition-colors ${
                  active
                    ? 'border-emerald-500/50 bg-emerald-500/15 text-emerald-200'
                    : 'border-slate-800 bg-slate-950/60 text-slate-500 hover:text-slate-300'
                }`}
                title={`${item === 'ALL' ? 'All entity types' : item} · ${count} marks`}
              >
                {item === 'ALL' ? 'All' : item} {count}
              </button>
            );
          })}
          <span className="ml-auto font-mono text-[8px] text-slate-600">
            [ / ] jump
          </span>
        </div>
      )}
      <div className={fillHeight ? 'flex min-h-0 flex-1' : 'flex min-h-[220px]'}>
        <div
          ref={scrollRef}
          id="analyst-transcript"
          onScroll={scheduleLens}
          className={`nlp-annotated min-w-0 flex-1 overflow-y-auto whitespace-pre-wrap px-7 py-5 text-[12px] leading-[1.65] text-slate-300 [scrollbar-gutter:stable] [scroll-behavior:smooth] [overscroll-behavior:contain] ${
            fillHeight ? 'h-full max-h-none' : 'max-h-72'
          }`}
        >
          <div
            className="mx-auto max-w-[72ch]"
            // The server escapes every non-mark character before storing this
            // HTML; the only tags are entity marks.
            dangerouslySetInnerHTML={{ __html: html }}
          />
        </div>
        {orderedEntities.length > 0 && (
          <div
            ref={trackRef}
            role="slider"
            aria-label="Annotated transcript minimap"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(
              (lens.top + lens.height / 2) || 0,
            )}
            tabIndex={0}
            onPointerDown={beginScrub}
            onPointerMove={moveScrub}
            onPointerUp={endScrub}
            onPointerCancel={endScrub}
            className="relative my-2 mr-1 hidden w-4 shrink-0 cursor-pointer touch-none select-none rounded border border-slate-700/80 bg-slate-950/80 md:block"
            title="Entity minimap — click or drag to scrub"
          >
            <div className="pointer-events-none absolute inset-y-1 left-1/2 w-px -translate-x-1/2 bg-slate-800" />
            {orderedEntities.map((entity, index) => {
              const active = activeFilter === 'ALL' || entity.label === activeFilter;
              const topPct = entityTopPercent(entity.start, text.length);
              return (
                <span
                  key={`${entity.start}-${entity.end}-${entity.label}-${index}`}
                  onPointerEnter={() => setHovered(entity)}
                  onPointerLeave={() => setHovered(current => (
                    current === entity ? null : current
                  ))}
                  className={`absolute left-0.5 right-0.5 rounded-sm ${TICK_TONE[entity.label]}`}
                  style={{
                    top: `${topPct}%`,
                    height: active && activeFilter !== 'ALL' ? 3 : 2,
                    opacity: active ? 1 : 0.15,
                  }}
                />
              );
            })}
            <div
              className="pointer-events-none absolute inset-x-0 rounded-sm border border-white/20"
              style={{
                top: `${lens.top}%`,
                height: `${lens.height}%`,
                backgroundColor: 'rgba(255, 255, 255, 0.08)',
              }}
            />
            {hovered && (
              <div
                className="pointer-events-none absolute right-full z-20 mr-2 max-w-[260px] -translate-y-1/2 whitespace-nowrap rounded border border-slate-700 bg-slate-900/95 px-2 py-1 font-mono text-[9px] text-slate-200 shadow-lg"
                style={{ top: `${hoverTop}%` }}
              >
                <span className="font-semibold text-white">{hovered.label}</span>
                <span className="text-slate-500"> · </span>
                <span>{hovered.text}</span>
                <span className="text-slate-500"> ({hovered.start.toLocaleString('en-GB')})</span>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default memo(AnnotatedTranscript);
