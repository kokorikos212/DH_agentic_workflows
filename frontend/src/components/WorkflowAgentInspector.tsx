import { useEffect, useRef, type ReactNode } from 'react';
import { Layers, Maximize2, MessageSquare } from 'lucide-react';

import type { CanvasChatMessage } from '../api';
import CanvasAgentChatOverlay from './CanvasAgentChatOverlay';
import type { GraphNodeData } from '../graph/vis';

export interface WorkflowAgentInspectorProps {
  selected: GraphNodeData | null;
  user: string;
  project: string;
  personaFolder?: string;
  view: 'prompt' | 'chat';
  messages: CanvasChatMessage[];
  onMessages: (
    updater: (previous: CanvasChatMessage[]) => CanvasChatMessage[]
  ) => void;
  onViewChange: (view: 'prompt' | 'chat') => void;
  /** Collapse the chat window to a rail. The chat stays mounted (hidden) so
   *  a running reply survives the trip; the rail carries the restore control. */
  isMinimized?: boolean;
  onToggleMinimize?: () => void;
  /** Persist an edited prompt back to the agent's vault note. */
  onSavePrompt?: (prompt: string) => Promise<void>;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
  id?: string;
  className?: string;
  /** Extra content above the agent body (selection summary, node details). */
  children?: ReactNode;
  emptyTitle?: string;
  emptyBody?: string;
}

/** The "Selected agent" sub-dashboard shared by the RDF and spatial views.
 *
 * Both canvases expose the same note-backed persona, so they must not grow
 * two subtly different inspectors. The parent owns selection and transcripts;
 * this pane only renders the chosen agent and switches between its prompt and
 * its chat.
 */
export default function WorkflowAgentInspector({
  selected,
  user,
  project,
  personaFolder,
  view,
  messages,
  onMessages,
  onViewChange,
  isMinimized = false,
  onToggleMinimize,
  onSavePrompt,
  onLog,
  id,
  className = '',
  children,
  emptyTitle = 'Select an agent node to read its prompt or start a chat.',
  emptyBody = 'The full note body travels with the graph; the chat reads the same note on the server.',
}: WorkflowAgentInspectorProps) {
  const collapsed = Boolean(
    isMinimized && onToggleMinimize && selected && view === 'chat'
  );
  const restoreRef = useRef<HTMLButtonElement | null>(null);

  // The minimize control disappears with the hidden aside; hand keyboard
  // focus to the rail so the window can be reopened without a mouse.
  useEffect(() => {
    if (collapsed) restoreRef.current?.focus();
  }, [collapsed]);

  return (
    <>
      <aside
        id={id}
        className={`bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col overflow-hidden ${
          collapsed ? 'hidden' : ''
        } ${className}`}
      >
      {children}
      {selected && view === 'chat' ? (
        <div className="flex-1 min-h-0">
          <CanvasAgentChatOverlay
            key={selected.id}
            user={user}
            project={project}
            personaFolder={personaFolder}
            agent={selected}
            messages={messages}
            onMessages={onMessages}
            onClose={() => onViewChange('prompt')}
            onLog={onLog}
            onMinimize={onToggleMinimize}
            onSavePrompt={onSavePrompt}
          />
        </div>
      ) : selected ? (
        <>
          <div className="border-b border-slate-800 pb-3">
            <span className="text-[10px] uppercase tracking-wider text-slate-500 font-mono">Selected agent</span>
            <h2 className="text-base font-semibold text-white truncate">{selected.label}</h2>
            <code className="text-[11px] text-slate-500 font-mono break-all">{selected.id}</code>
          </div>
          <div className="flex flex-wrap gap-1.5 py-3">
            <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-sky-500/10 border border-sky-500/30 text-sky-300">
              model: {selected.model || 'default'}
            </span>
            <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-fuchsia-500/10 border border-fuchsia-500/30 text-fuchsia-300">
              pipeline: {selected.pipeline || 'default'}
            </span>
          </div>
          <div className="flex-1 min-h-0 flex flex-col">
            <span className="text-[10px] uppercase tracking-wider text-slate-500 font-mono">
              System prompt & operational context
            </span>
            {selected.systemPrompt?.trim() ? (
              <pre className="mt-1.5 flex-1 min-h-0 overflow-y-auto whitespace-pre-wrap break-words rounded-lg bg-slate-950 border border-slate-800 p-3 text-[12px] leading-relaxed text-slate-300 font-mono">
                {selected.systemPrompt}
              </pre>
            ) : (
              <div className="mt-1.5 flex-1 flex items-center justify-center rounded-lg border border-dashed border-slate-800 bg-slate-950/60 p-4 text-center">
                <p className="text-xs text-slate-500 max-w-[240px]">
                  This note has no body text yet. Add the agent&apos;s instructions
                  below the frontmatter and reload the vault.
                </p>
              </div>
            )}
          </div>
          <button
            type="button"
            id="toggle-chat-view"
            onClick={() => onViewChange('chat')}
            disabled={!selected.systemPrompt?.trim()}
            title={
              selected.systemPrompt?.trim()
                ? `Chat with ${selected.label}`
                : 'Add a system prompt to this note before chatting.'
            }
            className="mt-3 flex items-center justify-center gap-2 bg-fuchsia-600 hover:bg-fuchsia-500 disabled:opacity-50 disabled:cursor-not-allowed active:scale-[0.99] text-white text-xs font-semibold px-3.5 py-2.5 rounded-lg shadow-lg shadow-fuchsia-600/20 transition-all cursor-pointer"
          >
            <MessageSquare className="w-4 h-4" />
            <span>Chat with this agent</span>
          </button>
        </>
      ) : (
        <div className="flex-1 flex flex-col items-center justify-center text-center gap-2">
          <Layers className="w-8 h-8 text-slate-700" />
          <p className="text-sm text-slate-400">{emptyTitle}</p>
          <p className="text-xs text-slate-600 max-w-[240px]">{emptyBody}</p>
        </div>
      )}
      </aside>
      {collapsed && selected && (
        <aside
          id="workflow-chat-minimized"
          aria-label="Minimized agent chat"
          className="flex h-12 w-full shrink-0 items-center justify-center rounded-xl border border-slate-800 bg-slate-900 p-1 xl:h-[var(--stage-height)] xl:w-14 xl:p-1.5"
        >
          <button
            type="button"
            id="workflow-chat-restore"
            ref={restoreRef}
            onClick={onToggleMinimize}
            title={`Restore chat with ${selected.label}`}
            aria-label={`Restore chat with ${selected.label}`}
            className="group flex h-full w-full cursor-pointer flex-row items-center justify-center gap-2 rounded-lg text-slate-400 transition-colors hover:bg-slate-800 hover:text-white xl:flex-col xl:gap-3"
          >
            <span className="flex h-7 w-7 items-center justify-center rounded-md border border-slate-700 bg-slate-800 text-slate-300 transition-colors group-hover:bg-slate-700 group-hover:text-white">
              <Maximize2 className="h-3 w-3" />
            </span>
            <MessageSquare className="h-3.5 w-3.5 text-fuchsia-400" />
            <span className="max-w-[200px] truncate text-[10px] font-mono uppercase tracking-wider xl:max-w-none xl:[writing-mode:vertical-rl]">
              Chat · {selected.label}
            </span>
          </button>
        </aside>
      )}
    </>
  );
}
