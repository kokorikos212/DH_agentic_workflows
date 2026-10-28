import type { GraphNodeData } from '../graph/vis';
import type { CanvasChatMessage } from '../api';
import CanvasAgentChatOverlay from './CanvasAgentChatOverlay';

export interface AgentCanvasLeafProps {
  agentId: string;
  /** Prefix every DOM id, so several leaves can be mounted at once. */
  domPrefix: string;
  /** Only the active leaf is visible; the rest stay mounted but hidden. */
  active: boolean;
  /** Leaf height in pixels, already capped by the canvas content box. */
  height: number;
  user: string;
  project: string;
  agent: GraphNodeData;
  messages: CanvasChatMessage[];
  onMessages: (
    updater: (previous: CanvasChatMessage[]) => CanvasChatMessage[]
  ) => void;
  onClose: () => void;
  onSavePrompt?: (prompt: string) => Promise<void>;
  isExpanded: boolean;
  onToggleExpand: () => void;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
}

/** The canvas leaf body: one agent conversation anchored beside its card.
 *  It is deliberately thin — the overlay owns the transcript, composer,
 *  streaming and dictation; the leaf only fixes the shell's size. */
export default function AgentCanvasLeaf({
  agentId,
  domPrefix,
  active,
  height,
  user,
  project,
  agent,
  messages,
  onMessages,
  onClose,
  onSavePrompt,
  isExpanded,
  onToggleExpand,
  onLog,
}: AgentCanvasLeafProps) {
  return (
    <div
      id={active ? 'agent-canvas-leaf' : undefined}
      data-agent-id={agentId}
      className="flex min-h-0 flex-col overflow-hidden rounded-xl border border-fuchsia-500/40 bg-slate-900 shadow-2xl shadow-slate-950/60"
      style={{ height }}
    >
      <CanvasAgentChatOverlay
        user={user}
        project={project}
        agent={agent}
        messages={messages}
        onMessages={onMessages}
        onClose={onClose}
        onSavePrompt={onSavePrompt}
        onLog={onLog}
        visible={active}
        domPrefix={domPrefix}
        closeLabel="Close chat"
        isExpanded={isExpanded}
        onToggleExpand={onToggleExpand}
      />
    </div>
  );
}
