import React, { useState } from 'react';
import { ActiveNavTab, GraphNode, GraphEdge, BatchJob, TelemetryLog } from './types';
import {
  INITIAL_NODES,
  INITIAL_EDGES,
  INITIAL_BATCH_JOBS,
  INITIAL_TELEMETRY_LOGS
} from './data/initialData';
import { Header } from './components/Header';
import { LeftDock } from './components/LeftDock';
import { GlobalGraphBus } from './components/GlobalGraphBus';
import { Wing1Ingestion } from './components/Wing1Ingestion';
import { Wing2GraphVisualizer } from './components/Wing2GraphVisualizer';
import { Wing3DeliberationModeling } from './components/Wing3DeliberationModeling';
import { TerminalView } from './components/TerminalView';
import { ExpandedViews } from './components/ExpandedViews';
import { Footer } from './components/Footer';
import { Modals } from './components/Modals';

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveNavTab>('workbench');
  const [nodes, setNodes] = useState<GraphNode[]>(INITIAL_NODES);
  const [edges, setEdges] = useState<GraphEdge[]>(INITIAL_EDGES);
  const [selectedNodeId, setSelectedNodeId] = useState<string>('pos-housing');
  const [activeRunTitle, setActiveRunTitle] = useState<string>('Run #104 [Budget Debate 2026]');
  const [batchJobs, setBatchJobs] = useState<BatchJob[]>(INITIAL_BATCH_JOBS);
  const [telemetryLogs, setTelemetryLogs] = useState<TelemetryLog[]>(INITIAL_TELEMETRY_LOGS);
  const [toastMessage, setToastMessage] = useState<string | null>(null);
  const [isSpecModalOpen, setIsSpecModalOpen] = useState(false);
  const [isTelemetryModalOpen, setIsTelemetryModalOpen] = useState(false);
  const [wing1Collapsed, setWing1Collapsed] = useState(false);
  const [wing3Collapsed, setWing3Collapsed] = useState(false);

  const triggerNotification = (msg: string) => {
    setToastMessage(msg);
    setTimeout(() => {
      setToastMessage((current) => (current === msg ? null : current));
    }, 4000);
  };

  const addTelemetryLog = (log: Omit<TelemetryLog, 'id'>) => {
    const newLog: TelemetryLog = {
      ...log,
      id: `log-${Date.now()}`
    };
    setTelemetryLogs((prev) => [newLog, ...prev]);
  };

  return (
    <div className="bg-[#0e1320] text-[#dee2f5] min-h-screen flex flex-col font-body-md selection:bg-primary selection:text-on-primary antialiased">
      {/* Toast Notification Banner */}
      {toastMessage && (
        <div className="fixed top-14 right-6 z-50 bg-surface-container-high/95 backdrop-blur-md border border-primary/40 text-primary px-3.5 py-2 rounded-lg shadow-2xl font-label-mono-xs text-[11px] flex items-center gap-2 animate-bounce">
          <span className="material-symbols-outlined text-[16px] text-secondary">info</span>
          <span>{toastMessage}</span>
          <button
            onClick={() => setToastMessage(null)}
            className="ml-2 hover:text-on-surface text-outline"
          >
            ✕
          </button>
        </div>
      )}

      {/* Global Left Dock */}
      <LeftDock
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onOpenSpecModal={() => setIsSpecModalOpen(true)}
        onOpenTelemetryModal={() => setIsTelemetryModalOpen(true)}
      />

      {/* Top Fixed Header */}
      <Header
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onTriggerNotification={triggerNotification}
      />

      {/* Main Dynamic Viewport */}
      <div className="pl-14 flex flex-col min-h-screen pt-24 pb-10">
        <main className="relative w-full flex-1 bg-surface px-4 py-3">
          <div className="flex flex-col w-full text-on-surface gap-y-3 pb-6">
            {/* Top Control & Transfer Strip: Global Graph Bus */}
            <GlobalGraphBus
              activeRunTitle={activeRunTitle}
              tripleCount={142}
              onPipeToWing3={() => {
                setActiveTab('workbench');
                triggerNotification('Piped active 142 triples to Wing 3 SPARQL triplestore.');
              }}
              onFullscreenToggle={() => {
                setActiveTab('visualizer');
                triggerNotification('Expanded graph visualizer into full canvas view.');
              }}
              onTriggerNotification={triggerNotification}
            />

            {/* Screen Switching based on Active Tab */}
            {activeTab === 'workbench' && (
              <div className="grid grid-cols-1 xl:grid-cols-12 gap-3 items-start w-full">
                {/* WING 1: INGESTION, ARCHIVAL & RAW MEDIA (Left 3 cols) */}
                <div className={wing1Collapsed ? 'xl:col-span-1' : 'xl:col-span-3'}>
                  <Wing1Ingestion
                    batchJobs={batchJobs}
                    telemetryLogs={telemetryLogs}
                    onTriggerNotification={triggerNotification}
                    onAddLog={addTelemetryLog}
                    isCollapsed={wing1Collapsed}
                    onToggleCollapse={() => setWing1Collapsed(!wing1Collapsed)}
                  />
                </div>

                {/* WING 2: MULTI-TAB GRAPH VISUALIZER & GROUND TRUTH (Center 5 cols) */}
                <div
                  className={
                    wing1Collapsed && wing3Collapsed
                      ? 'xl:col-span-10'
                      : wing1Collapsed || wing3Collapsed
                      ? 'xl:col-span-7'
                      : 'xl:col-span-5'
                  }
                >
                  <Wing2GraphVisualizer
                    nodes={nodes}
                    edges={edges}
                    selectedNodeId={selectedNodeId}
                    onSelectNode={setSelectedNodeId}
                    activeRunTitle={activeRunTitle}
                    onChangeRunTitle={setActiveRunTitle}
                    onTriggerNotification={triggerNotification}
                    onFullscreenToggle={() => setActiveTab('visualizer')}
                  />
                </div>

                {/* WING 3: MODELING, SPARQL & DELIBERATION ECONOMICS (Right 4 cols) */}
                <div className={wing3Collapsed ? 'xl:col-span-1' : 'xl:col-span-4'}>
                  <Wing3DeliberationModeling
                    onTriggerNotification={triggerNotification}
                    isCollapsed={wing3Collapsed}
                    onToggleCollapse={() => setWing3Collapsed(!wing3Collapsed)}
                  />
                </div>
              </div>
            )}

            {activeTab === 'ingestion' && (
              <ExpandedViews
                activeTab="ingestion"
                onTriggerNotification={triggerNotification}
              />
            )}

            {activeTab === 'visualizer' && (
              <div className="w-full">
                <Wing2GraphVisualizer
                  nodes={nodes}
                  edges={edges}
                  selectedNodeId={selectedNodeId}
                  onSelectNode={setSelectedNodeId}
                  activeRunTitle={activeRunTitle}
                  onChangeRunTitle={setActiveRunTitle}
                  onTriggerNotification={triggerNotification}
                  onFullscreenToggle={() => setActiveTab('workbench')}
                />
              </div>
            )}

            {activeTab === 'sparql' && (
              <div className="w-full max-w-4xl mx-auto">
                <Wing3DeliberationModeling
                  onTriggerNotification={triggerNotification}
                />
              </div>
            )}

            {activeTab === 'consensus' && (
              <ExpandedViews
                activeTab="consensus"
                onTriggerNotification={triggerNotification}
              />
            )}

            {activeTab === 'terminal' && (
              <TerminalView onTriggerNotification={triggerNotification} />
            )}
          </div>
        </main>

        {/* Status & Telemetry Footer Strip */}
        <Footer
          tripleCount={142}
          nodeCount={18}
          edgeCount={26}
          onOpenTerminal={() => setActiveTab('terminal')}
        />
      </div>

      {/* Auxiliary Modals */}
      <Modals
        isSpecOpen={isSpecModalOpen}
        onCloseSpec={() => setIsSpecModalOpen(false)}
        isTelemetryOpen={isTelemetryModalOpen}
        onCloseTelemetry={() => setIsTelemetryModalOpen(false)}
      />
    </div>
  );
}
