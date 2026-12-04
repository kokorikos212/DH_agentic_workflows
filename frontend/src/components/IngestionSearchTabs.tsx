import { useState, type ReactNode } from 'react';
import { FolderTree, Search, Upload } from 'lucide-react';

import type { StudioHandoff, WorkbenchScope } from '../api';
import UnifiedWorkbench from './UnifiedWorkbench';
import UserDatabaseBrowser from './UserDatabaseBrowser';

interface IngestionSearchTabsProps {
  userId: string;
  projectId: string;
  /** Builds the full ingestion deck (video, audio, scan, channel). */
  renderIngestion: () => ReactNode;
  onUseInStudio: (handoff: StudioHandoff) => void;
  onWorkbenchContextChange?: (context: {
    query: string;
    scope: WorkbenchScope;
    active_speech_id: string;
    selected_agent_ids: string[];
    entity_type_filter: string;
    speech_count: number;
    speaker_count: number;
  }) => void;
}

type WorkspaceTab = 'workbench' | 'ingestion' | 'database';

export default function IngestionSearchTabs({
  userId,
  projectId,
  renderIngestion,
  onUseInStudio,
  onWorkbenchContextChange,
}: IngestionSearchTabsProps) {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('workbench');

  return (
    <section
      id="ingestion-search-workspace"
      className="flex h-full min-h-0 flex-col gap-2 animate-fadeIn"
    >
      <div className="no-scrollbar flex shrink-0 items-center gap-2 overflow-x-auto rounded-lg border border-slate-800 bg-slate-900/90 p-1">
        <button
          type="button"
          id="tab-unified-workbench"
          onClick={() => setActiveTab('workbench')}
          aria-label="Research Workbench"
          className={`flex min-h-11 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-md px-3 py-1 text-[10px] font-semibold transition-colors lg:min-h-0 ${
            activeTab === 'workbench'
              ? 'bg-cyan-600 text-white'
              : 'text-slate-400 hover:bg-slate-950 hover:text-slate-200'
          }`}
        >
          <Search className="h-3.5 w-3.5 shrink-0" />
          <span className="sm:hidden">Workbench</span>
          <span className="hidden sm:inline">Research Workbench</span>
        </button>
        <button
          type="button"
          id="tab-ingestion"
          onClick={() => setActiveTab('ingestion')}
          className={`flex min-h-11 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-md px-3 py-1 text-[10px] font-semibold transition-colors lg:min-h-0 ${
            activeTab === 'ingestion'
              ? 'bg-emerald-600 text-white'
              : 'text-slate-400 hover:bg-slate-950 hover:text-slate-200'
          }`}
        >
          <Upload className="h-3.5 w-3.5 shrink-0" />
          <span className="sm:hidden">Ingest</span>
          <span className="hidden sm:inline">Ingestion</span>
        </button>
        <button
          type="button"
          id="tab-user-database"
          onClick={() => setActiveTab('database')}
          aria-label="User Database Files"
          className={`flex min-h-11 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-md px-3 py-1 text-[10px] font-semibold transition-colors lg:min-h-0 ${
            activeTab === 'database'
              ? 'bg-indigo-600 text-white'
              : 'text-slate-400 hover:bg-slate-950 hover:text-slate-200'
          }`}
        >
          <FolderTree className="h-3.5 w-3.5 shrink-0" />
          <span className="sm:hidden">Files</span>
          <span className="hidden sm:inline">User Database Files</span>
        </button>
        <span className="ml-auto hidden px-2 font-mono text-[9px] text-slate-500 md:inline">
          {activeTab === 'workbench'
            ? 'Hybrid retrieval · NER · stylometry · transcript'
            : activeTab === 'ingestion'
              ? 'YouTube/stream · audio · scan/OCR · channel harvest'
              : `Read-only · data/users/${userId || '—'}`}
        </span>
      </div>

      <div
        className={activeTab === 'workbench'
          ? 'flex min-h-0 flex-1 flex-col'
          : 'hidden'}
        aria-hidden={activeTab !== 'workbench'}
      >
        <UnifiedWorkbench
          userId={userId}
          projectId={projectId}
          onUseInStudio={onUseInStudio}
          onOpenIngest={() => setActiveTab('ingestion')}
          onContextChange={onWorkbenchContextChange}
        />
      </div>
      {activeTab === 'ingestion' && (
        <div className="min-h-0 flex-1 overflow-y-auto pr-1">
          {renderIngestion()}
        </div>
      )}
      <div
        className={activeTab === 'database'
          ? 'min-h-0 flex-1 overflow-auto'
          : 'hidden'}
        aria-hidden={activeTab !== 'database'}
      >
        <UserDatabaseBrowser userId={userId} projectId={projectId} />
      </div>
    </section>
  );
}
