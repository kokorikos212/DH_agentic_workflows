import React from 'react';

interface FooterProps {
  tripleCount?: number;
  nodeCount?: number;
  edgeCount?: number;
  onOpenTerminal?: () => void;
}

export const Footer: React.FC<FooterProps> = ({
  tripleCount = 142,
  nodeCount = 18,
  edgeCount = 26,
  onOpenTerminal
}) => {
  return (
    <footer className="fixed bottom-0 left-14 right-0 h-8 bg-surface-container-lowest/95 backdrop-blur-md z-40 flex items-center justify-between px-4 font-label-mono-xs text-[11px] text-on-surface-variant border-t border-outline-variant/30 shadow-[0_-1px_4px_rgba(0,0,0,0.3)] select-none">
      <div className="flex items-center gap-4 overflow-hidden">
        <div
          onClick={onOpenTerminal}
          className="flex items-center gap-1.5 text-on-surface cursor-pointer hover:text-primary transition-colors"
          title="Click to launch Terminal Sandbox"
        >
          <span className="material-symbols-outlined text-primary text-[14px]">code</span>
          <span>graph.ttl ({tripleCount} triples, {nodeCount} nodes, {edgeCount} edges)</span>
        </div>

        <div className="hidden md:flex items-center gap-1.5 text-secondary">
          <span className="material-symbols-outlined text-[14px]">verified</span>
          <span>Invariant Engine: 100% Connected (0 floating nodes)</span>
        </div>
      </div>

      <div className="flex items-center gap-3 shrink-0">
        <div className="hidden lg:flex items-center gap-2 text-on-surface-variant text-[10px]">
          <span>RAM 11.4GB / 64GB</span>
          <span className="text-outline">·</span>
          <span>GPU: 32% (cuda:0)</span>
          <span className="text-outline">·</span>
          <span className="text-secondary">Whisper Idle</span>
        </div>

        <div className="flex items-center gap-1.5 pl-2 border-l border-surface-variant">
          <span className="w-2 h-2 rounded-full bg-secondary shadow-[0_0_6px_#45dfa4] animate-pulse"></span>
          <span className="text-on-surface font-medium">Synced Active TTL Buffer</span>
        </div>
      </div>
    </footer>
  );
};
