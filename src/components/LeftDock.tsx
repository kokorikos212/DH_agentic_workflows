import React from 'react';
import { ActiveNavTab } from '../types';

interface LeftDockProps {
  activeTab: ActiveNavTab;
  onSelectTab: (tab: ActiveNavTab) => void;
  onOpenSpecModal?: () => void;
  onOpenTelemetryModal?: () => void;
}

export const LeftDock: React.FC<LeftDockProps> = ({
  activeTab,
  onSelectTab,
  onOpenSpecModal,
  onOpenTelemetryModal
}) => {
  return (
    <aside className="fixed left-0 top-0 h-full w-14 bg-surface-container-lowest z-50 flex flex-col items-center py-3 justify-between border-r border-outline-variant/30 shadow-2xl">
      <div className="flex flex-col items-center gap-3 w-full">
        {/* Talos Core Icon */}
        <div
          onClick={() => onSelectTab('workbench')}
          className="w-9 h-9 rounded-lg bg-surface-container-high border border-primary/30 flex items-center justify-center text-primary hover:bg-surface-bright transition-colors cursor-pointer"
          title="Talos Deliberation Studio Core"
        >
          <span className="material-symbols-outlined text-[20px]">account_tree</span>
        </div>

        <div className="w-8 h-[1px] bg-surface-variant my-1" />

        <div className="flex flex-col items-center gap-1.5 w-full">
          {/* Database Dock */}
          <button
            onClick={() => onSelectTab('sparql')}
            className="w-10 h-10 rounded-lg flex items-center justify-center text-on-surface-variant hover:bg-surface-container-high hover:text-primary transition-all group relative"
            title="Database Dock: db/political.db"
            type="button"
          >
            <span className="material-symbols-outlined text-[20px]">database</span>
            <span className="absolute left-12 ml-2 px-2 py-0.5 bg-surface-container-highest text-on-surface font-label-mono-xs text-[10px] rounded shadow-lg pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity z-50 whitespace-nowrap">
              db/political.db
            </span>
          </button>

          {/* Civic Discourse Harvester */}
          <button
            onClick={() => onSelectTab('ingestion')}
            className={`w-10 h-10 rounded-lg flex items-center justify-center transition-all group relative ${
              activeTab === 'ingestion'
                ? 'text-secondary bg-surface-container-high/60 border-l-2 border-secondary'
                : 'text-on-surface-variant hover:bg-surface-container-high hover:text-secondary'
            }`}
            title="Civic Discourse Harvester"
            type="button"
          >
            <span className="material-symbols-outlined text-[20px]">live_tv</span>
            <span className="absolute left-12 ml-2 px-2 py-0.5 bg-surface-container-highest text-on-surface font-label-mono-xs text-[10px] rounded shadow-lg pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity z-50 whitespace-nowrap">
              Civic Harvester
            </span>
          </button>

          {/* Topology Visualizer */}
          <button
            onClick={() => onSelectTab('visualizer')}
            className={`w-10 h-10 rounded-lg flex items-center justify-center transition-all group relative ${
              activeTab === 'visualizer'
                ? 'text-primary bg-surface-container-high/60 border-l-2 border-primary'
                : 'text-on-surface-variant hover:bg-surface-container-high hover:text-primary'
            }`}
            title="Topology Visualizer"
            type="button"
          >
            <span className="material-symbols-outlined text-[20px]">bubble_chart</span>
            <span className="absolute left-12 ml-2 px-2 py-0.5 bg-surface-container-highest text-on-surface font-label-mono-xs text-[10px] rounded shadow-lg pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity z-50 whitespace-nowrap">
              RDF Visualizer
            </span>
          </button>

          {/* SPARQL Semantic Modeling */}
          <button
            onClick={() => onSelectTab('sparql')}
            className={`w-10 h-10 rounded-lg flex items-center justify-center transition-all group relative ${
              activeTab === 'sparql'
                ? 'text-tertiary bg-surface-container-high/60 border-l-2 border-tertiary'
                : 'text-on-surface-variant hover:bg-surface-container-high hover:text-tertiary'
            }`}
            title="SPARQL Semantic Modeling"
            type="button"
          >
            <span className="material-symbols-outlined text-[20px]">query_stats</span>
            <span className="absolute left-12 ml-2 px-2 py-0.5 bg-surface-container-highest text-on-surface font-label-mono-xs text-[10px] rounded shadow-lg pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity z-50 whitespace-nowrap">
              SPARQL Engine
            </span>
          </button>

          {/* Consensus Economics & Welfare Mass */}
          <button
            onClick={() => onSelectTab('consensus')}
            className={`w-10 h-10 rounded-lg flex items-center justify-center transition-all group relative ${
              activeTab === 'consensus'
                ? 'text-amber-400 bg-surface-container-high/60 border-l-2 border-amber-400'
                : 'text-on-surface-variant hover:bg-surface-container-high hover:text-amber-400'
            }`}
            title="Consensus Economics & Deliberative Welfare Mass"
            type="button"
          >
            <span className="material-symbols-outlined text-[20px]">toll</span>
            <span className="absolute left-12 ml-2 px-2 py-0.5 bg-surface-container-highest text-on-surface font-label-mono-xs text-[10px] rounded shadow-lg pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity z-50 whitespace-nowrap">
              Deliberative Welfare Mass
            </span>
          </button>

          {/* PTY Terminal Shell */}
          <button
            onClick={() => onSelectTab('terminal')}
            className={`w-10 h-10 rounded-lg flex items-center justify-center transition-all group relative ${
              activeTab === 'terminal'
                ? 'text-primary bg-surface-container-high/60 border-l-2 border-primary'
                : 'text-on-surface-variant hover:bg-surface-container-high hover:text-primary'
            }`}
            title="PTY Terminal Sandboxed Shell"
            type="button"
          >
            <span className="material-symbols-outlined text-[20px]">terminal</span>
            <span className="absolute left-12 ml-2 px-2 py-0.5 bg-surface-container-highest text-on-surface font-label-mono-xs text-[10px] rounded shadow-lg pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity z-50 whitespace-nowrap">
              Shell Sandbox
            </span>
          </button>
        </div>
      </div>

      <div className="flex flex-col items-center gap-2 w-full pb-3">
        <button
          onClick={onOpenTelemetryModal}
          className="w-10 h-10 rounded-lg flex items-center justify-center text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface transition-all group relative"
          title="Telemetry & Invariant Logs"
          type="button"
        >
          <span className="material-symbols-outlined text-[20px]">vital_signs</span>
          <span className="absolute left-12 ml-2 px-2 py-0.5 bg-surface-container-highest text-on-surface font-label-mono-xs text-[10px] rounded shadow-lg pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity z-50 whitespace-nowrap">
            Telemetry & Invariants
          </span>
        </button>

        <button
          onClick={onOpenSpecModal}
          className="w-10 h-10 rounded-lg flex items-center justify-center text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface transition-all group relative"
          title="W3C Micro-Ontology Spec"
          type="button"
        >
          <span className="material-symbols-outlined text-[20px]">menu_book</span>
          <span className="absolute left-12 ml-2 px-2 py-0.5 bg-surface-container-highest text-on-surface font-label-mono-xs text-[10px] rounded shadow-lg pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity z-50 whitespace-nowrap">
            W3C Micro-Ontology Spec
          </span>
        </button>
      </div>
    </aside>
  );
};
