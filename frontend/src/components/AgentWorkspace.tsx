import { MessageSquare, Minimize2, User } from 'lucide-react';

import type { CanvasChatMessage } from '../api';
import type { GraphNodeData } from '../graph/vis';
import AgentPromptEditor, { type AgentPromptSaved } from './AgentPromptEditor';
import AgentPrivateLogView from './AgentPrivateLogView';
import CanvasAgentChatOverlay, {
  type AgentChatBroadcast,
} from './CanvasAgentChatOverlay';

export interface AgentWorkspaceProps {
  user: string;
  project: string;
  personaFolder?: string;
  agent: GraphNodeData;
  /** The visible tab. Every opened workspace stays mounted; inactive ones are
   *  hidden but their chat keeps streaming and their dashboard state holds. */
  active: boolean;
  /** This agent's own transcript, stored by the studio per agent id. */
  messages: CanvasChatMessage[];
  onMessages: (
    updater: (previous: CanvasChatMessage[]) => CanvasChatMessage[]
  ) => void;
  broadcast?: AgentChatBroadcast | null;
  /** Stable DOM suffix for this agent (its id through `domSafe`). */
  domSuffix: string;
  /** Bumped by the studio's Reload vault action. */
  privateRefreshSeq?: number;
  /** True while the studio stage fills the screen. The canvas header that
   *  normally carries the Exit button is not mounted while a workspace is
   *  open, so the workspace header offers the way out instead. */
  isFullscreen?: boolean;
  onExitFullscreen?: () => void;
  /** A saved note replaces the local model/prompt copies in the studio. */
  onSavedPrompt: (agentId: string, note: AgentPromptSaved) => void;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
}

/** One persona's integrated workspace, in normal page flow.
 *
 * Three dashboards share the row — Prompt Engineering, the Private Log Graph
 * and Active Statements & Chat. The chat is the same streaming cell the
 * inspector used, embedded here instead of floating over the canvas, and it
 * stays mounted while another persona's tab is visible.
 */
export default function AgentWorkspace({
  user,
  project,
  personaFolder,
  agent,
  active,
  messages,
  onMessages,
  broadcast = null,
  domSuffix,
  privateRefreshSeq = 0,
  isFullscreen = false,
  onExitFullscreen,
  onSavedPrompt,
  onLog,
}: AgentWorkspaceProps) {
  const suffix = domSuffix;
  return (
    <section
      id={`agent-workspace-${suffix}`}
      role="tabpanel"
      aria-hidden={!active}
      data-active={active ? 'true' : 'false'}
      data-agent-id={agent.id}
      className={
        active
          ? 'flex h-full min-h-0 flex-col'
          : 'hidden h-full min-h-0 flex-col'
      }
    >
      <div className="flex flex-wrap items-center gap-2 border-b border-slate-800 px-3 py-2">
        <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-fuchsia-500/30 bg-fuchsia-500/10">
          <User className="h-3.5 w-3.5 text-fuchsia-300" />
        </span>
        <div className="min-w-0">
          <h2 className="truncate text-sm font-semibold text-white">
            {agent.label}
          </h2>
          <code className="block truncate text-[10px] font-mono text-slate-500">
            {agent.id}
          </code>
        </div>
        <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 text-[10px] font-mono text-sky-300">
          model: {agent.model || 'default'}
        </span>
        <div className="ml-auto flex items-center gap-2">
          <span className="hidden text-[9px] font-mono uppercase tracking-wider text-slate-600 lg:block">
            Private workspace · prompt · log · chat
          </span>
          {isFullscreen && onExitFullscreen && (
            <button
              type="button"
              id={`agent-workspace-fullscreen-exit-${suffix}`}
              onClick={onExitFullscreen}
              title="Leave full screen (Esc)"
              aria-label="Leave full screen"
              className="flex h-7 items-center gap-1 rounded-md border border-slate-700 bg-slate-800 px-2 text-[10px] font-medium text-slate-300 transition-colors hover:bg-slate-700 hover:text-white cursor-pointer"
            >
              <Minimize2 className="h-3 w-3" />
              <span>Exit full screen</span>
            </button>
          )}
        </div>
      </div>

      <div className="grid min-h-0 flex-1 grid-cols-1 gap-2 overflow-y-auto p-2 xl:grid-cols-12 xl:overflow-hidden">
        <div className="min-h-[380px] xl:col-span-3 xl:min-h-0">
          <AgentPromptEditor
            user={user}
            project={project}
            agentId={agent.id}
            personaFolder={personaFolder}
            domSuffix={suffix}
            onSaved={note => onSavedPrompt(agent.id, note)}
            onLog={onLog}
          />
        </div>

        <div className="min-h-[420px] xl:col-span-4 xl:min-h-0">
          <AgentPrivateLogView
            user={user}
            project={project}
            personaFolder={personaFolder}
            agentId={agent.id}
            agentLabel={agent.label}
            domSuffix={suffix}
            refreshSeq={privateRefreshSeq}
            onLog={onLog}
          />
        </div>

        <div
          id={`agent-active-dashboard-${suffix}`}
          className="flex min-h-[480px] min-w-0 flex-col rounded-xl border border-slate-800 bg-slate-900/70 p-2.5 xl:col-span-5 xl:min-h-0"
        >
          <CanvasAgentChatOverlay
            embedded
            user={user}
            project={project}
            personaFolder={personaFolder}
            agent={agent}
            messages={messages}
            onMessages={onMessages}
            domPrefix={`agent-workspace-chat-${suffix}`}
            visible={active}
            broadcast={broadcast}
            onLog={onLog}
          />
        </div>
      </div>

      <div className="flex items-center gap-1.5 border-t border-slate-800 px-3 py-1 text-[9px] font-mono text-slate-600">
        <MessageSquare className="h-2.5 w-2.5" />
        <span>
          Switching tabs never resets this conversation; replies keep
          streaming in the background.
        </span>
      </div>
    </section>
  );
}
