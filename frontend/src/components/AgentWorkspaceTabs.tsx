import type { ReactNode } from 'react';
import { LayoutGrid, Users, User } from 'lucide-react';

import type { GraphNodeData } from '../graph/vis';
import { domSafe } from './domSafe';

export interface AgentWorkspaceTabsProps {
  /** The canvas's persona cards, in canvas order. Every agent gets a tab even
   *  before its workspace has been opened. */
  agents: GraphNodeData[];
  /** The visible workspace, or ``null`` for the spatial canvas. */
  activeId: string | null;
  /** Agent ids whose workspace is mounted; the chat keeps streaming there
   *  even while the canvas tab is visible. */
  openIds: string[];
  onSelect: (agentId: string | null) => void;
  /** Studio-wide controls (broadcast) pinned to the right edge. */
  children?: ReactNode;
}

/** The studio's full-width persona selector.
 *
 * In normal flow above the stage — never floating over the canvas — so the
 * tab strip cannot cover a card and the same row says where you are. Selecting
 * a tab only changes which workspace is visible; the other workspaces stay
 * mounted and keep their transcripts and streaming turns.
 */
export default function AgentWorkspaceTabs({
  agents,
  activeId,
  openIds,
  onSelect,
  children,
}: AgentWorkspaceTabsProps) {
  return (
    <div
      id="agent-workspace-tabs"
      className="flex w-full flex-wrap items-center gap-2 rounded-xl border border-slate-800 bg-slate-900 px-2 py-1.5"
    >
      <div
        role="tablist"
        aria-label="Agent workspaces"
        className="flex min-w-0 flex-1 items-center gap-1 overflow-x-auto"
      >
        <button
          type="button"
          id="agent-workspace-tab-canvas"
          role="tab"
          aria-selected={activeId === null}
          aria-controls="workflow-spatial-stage"
          onClick={() => onSelect(null)}
          title="Show the Obsidian spatial canvas"
          className={`flex shrink-0 items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[11px] font-semibold transition-colors cursor-pointer ${
            activeId === null
              ? 'border-fuchsia-500/60 bg-fuchsia-600 text-white shadow-sm shadow-fuchsia-950/40'
              : 'border-transparent text-slate-400 hover:bg-slate-800 hover:text-slate-200'
          }`}
        >
          <LayoutGrid className="h-3.5 w-3.5" />
          <span>Canvas</span>
        </button>

        {agents.length === 0 ? (
          <span className="px-2 text-[10px] font-mono text-slate-600">
            No persona cards on this canvas
          </span>
        ) : (
          agents.map(agent => {
            const active = activeId === agent.id;
            const open = openIds.includes(agent.id);
            const slug = domSafe(agent.id);
            return (
              <button
                key={agent.id}
                type="button"
                id={`agent-workspace-tab-${slug}`}
                role="tab"
                aria-selected={active}
                aria-controls={`agent-workspace-${slug}`}
                onClick={() => onSelect(agent.id)}
                title={`${agent.label} — ${agent.id} — prompt, private log and chat`}
                className={`flex min-w-0 shrink-0 items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[11px] font-semibold transition-colors cursor-pointer ${
                  active
                    ? 'border-fuchsia-500/60 bg-fuchsia-600 text-white shadow-sm shadow-fuchsia-950/40'
                    : 'border-slate-700/70 bg-slate-950/60 text-slate-300 hover:border-fuchsia-500/40 hover:text-white'
                }`}
              >
                <User className={`h-3.5 w-3.5 ${
                  active ? 'text-white' : 'text-fuchsia-300'}`} />
                <span className="flex min-w-0 flex-col items-start leading-tight">
                  <span className="max-w-[180px] truncate">{agent.label}</span>
                  <code className="max-w-[180px] truncate font-mono text-[8px] font-normal opacity-60">
                    {agent.id}
                  </code>
                </span>
                {open && (
                  <span
                    data-workspace-open="true"
                    title="Workspace open — its conversation keeps running"
                    className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                      active ? 'bg-white/80' : 'bg-emerald-400'
                    }`}
                  />
                )}
              </button>
            );
          })
        )}
      </div>

      {children && (
        <div className="flex shrink-0 items-center gap-1.5 border-l border-slate-800 pl-2">
          {children}
        </div>
      )}
      <span className="hidden shrink-0 items-center gap-1 text-[9px] font-mono text-slate-600 2xl:flex">
        <Users className="h-2.5 w-2.5" />
        {agents.length} persona{agents.length === 1 ? '' : 's'}
      </span>
    </div>
  );
}
