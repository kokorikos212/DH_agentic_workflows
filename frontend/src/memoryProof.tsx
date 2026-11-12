/** Proof surface for the cited-chat and memory-telemetry UI.
 *
 * Mounts the real `CanvasAgentChatOverlay` embedded, against a real backend
 * and a real agent store, so the headless-Chrome proof exercises the same
 * code path the interrogation panel uses. The harness types the fixed
 * question into the overlay's own composer, which is what makes the reply
 * (and its citations) come from the actual chat endpoint rather than a
 * fixture rendered into the page. */
import { useState } from 'react';
import { createRoot } from 'react-dom/client';
import type { CanvasChatMessage } from './api';
import CanvasAgentChatOverlay from './components/CanvasAgentChatOverlay';
import type { GraphNodeData } from './graph/vis';
import './index.css';

/** Below the 0.30 floor the gate does not retrieve, so the question has to
 *  be a phrase the stored stances actually match. */
const QUESTION = 'education funding';

function MemoryProof() {
  const params = new URLSearchParams(window.location.search);
  const user = params.get('user') ?? '';
  const project = params.get('project') ?? '';
  const agentId = params.get('agent') ?? '';
  const [messages, setMessages] = useState<CanvasChatMessage[]>([]);

  const agent: GraphNodeData = {
    id: agentId,
    label: agentId,
    type: 'talos:AgentNode',
    model: 'test-model',
  };

  return (
    <div className="flex h-screen flex-col gap-2 bg-slate-900 p-4 text-slate-200">
      <div className="flex items-center gap-3">
        <span className="text-xs text-slate-500">
          question: {QUESTION} · agent: {agentId} · type it into the composer
          and press Enter
        </span>
      </div>
      <div className="min-h-0 flex-1 rounded-xl border border-slate-800 bg-slate-900/60 p-3">
        <CanvasAgentChatOverlay
          user={user}
          project={project}
          agent={agent}
          messages={messages}
          onMessages={setMessages}
          embedded
          domPrefix="proof-chat"
        />
      </div>
    </div>
  );
}

createRoot(document.getElementById('proof-root')!).render(<MemoryProof />);
