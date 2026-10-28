import type { KeyboardEvent, ReactNode } from 'react';
import { X } from 'lucide-react';

import { domSafe } from './domSafe';

export interface SpatialAgentTab {
  id: string;
  label: string;
}

export interface SpatialAgentTabsProps {
  tabs: SpatialAgentTab[];
  activeId: string | null;
  onActivate: (id: string) => void;
  onClose: (id: string) => void;
  onCloseAll: () => void;
  /** Controls rendered on the same row, right of Close all (broadcast). */
  children?: ReactNode;
}

/** The floating Obsidian-style tab strip for canvas leaves. It overlays the
 *  top of the canvas stage instead of taking a row, so opening or closing a
 *  tab never changes the canvas viewport's measured height (and therefore
 *  never re-fits the cards). */
export default function SpatialAgentTabs({
  tabs,
  activeId,
  onActivate,
  onClose,
  onCloseAll,
  children,
}: SpatialAgentTabsProps) {
  const handleKeyDown = (
    event: KeyboardEvent<HTMLDivElement>,
    id: string,
  ) => {
    if (event.key !== 'Enter' && event.key !== ' ') return;
    event.preventDefault();
    onActivate(id);
  };

  return (
    <div
      id="spatial-agent-tabs"
      className="pointer-events-none absolute left-2 right-2 top-2 z-20 flex items-center gap-2"
    >
      <div
        role="tablist"
        aria-label="Open agent conversations"
        className="pointer-events-auto flex min-w-0 flex-1 items-center gap-1 overflow-x-auto rounded-lg border border-slate-700/80 bg-slate-950/90 px-1.5 py-1 shadow-lg shadow-slate-950/40 backdrop-blur"
      >
        {tabs.map(tab => {
          const active = tab.id === activeId;
          const safeId = domSafe(tab.id);
          return (
            <div
              key={tab.id}
              id={`spatial-agent-tab-${safeId}`}
              role="tab"
              aria-selected={active}
              tabIndex={0}
              title={tab.label}
              onClick={() => onActivate(tab.id)}
              onKeyDown={event => handleKeyDown(event, tab.id)}
              className={`group flex shrink-0 cursor-pointer items-center gap-1 rounded-md border px-2 py-0.5 text-[10px] font-medium transition-colors ${
                active
                  ? 'border-fuchsia-500/50 bg-fuchsia-500/15 text-fuchsia-100'
                  : 'border-transparent bg-slate-900/60 text-slate-400 hover:border-slate-700 hover:text-slate-200'
              }`}
            >
              <span className="max-w-[160px] truncate">{tab.label}</span>
              <button
                type="button"
                id={`spatial-agent-tab-close-${safeId}`}
                aria-label={`Close ${tab.label}`}
                title={`Close ${tab.label}`}
                onClick={event => {
                  event.stopPropagation();
                  onClose(tab.id);
                }}
                className="flex h-4 w-4 shrink-0 cursor-pointer items-center justify-center rounded text-slate-500 transition-colors hover:bg-slate-700 hover:text-white"
              >
                <X className="h-2.5 w-2.5" />
              </button>
            </div>
          );
        })}
      </div>
      <div className="pointer-events-auto flex shrink-0 items-center gap-1.5">
        {children}
        <button
          type="button"
          id="spatial-tabs-close-all"
          onClick={onCloseAll}
          className="flex cursor-pointer items-center gap-1 rounded-md border border-slate-700 bg-slate-900/90 px-2 py-1 text-[10px] font-medium text-slate-300 shadow-lg shadow-slate-950/40 transition-colors hover:bg-slate-700 hover:text-white"
        >
          <X className="h-3 w-3" />
          Close all
        </button>
      </div>
    </div>
  );
}
