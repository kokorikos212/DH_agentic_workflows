import React, { useState, useEffect, useRef } from 'react';
import { GraphNode, GraphEdge, NodeType } from '../types';

interface Wing2GraphVisualizerProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  selectedNodeId: string;
  onSelectNode: (nodeId: string) => void;
  activeRunTitle: string;
  onChangeRunTitle: (title: string) => void;
  onTriggerNotification: (msg: string) => void;
  onFullscreenToggle?: () => void;
}

export const Wing2GraphVisualizer: React.FC<Wing2GraphVisualizerProps> = ({
  nodes,
  edges,
  selectedNodeId,
  onSelectNode,
  activeRunTitle,
  onChangeRunTitle,
  onTriggerNotification,
  onFullscreenToggle
}) => {
  const [activeTab, setActiveTab] = useState<'run104' | 'run103' | 'overlay'>('run104');
  const [activeFilters, setActiveFilters] = useState<Record<NodeType, boolean>>({
    'ibis:Issue': true,
    'ibis:Position': true,
    'ibis:rebuts': true,
    'schema:Person': true,
    'skos:Concept': true
  });
  const [layoutMode, setLayoutMode] = useState<'force' | 'hierarchical'>('force');
  const [mentalToolActive, setMentalToolActive] = useState(true);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTimeSec, setCurrentTimeSec] = useState(868); // 14:28
  const totalDurationSec = 2535; // 42:15

  // Dragging support for SVG nodes
  const [nodePositions, setNodePositions] = useState<Record<string, { x: number; y: number }>>(() => {
    const initial: Record<string, { x: number; y: number }> = {};
    nodes.forEach((n) => {
      initial[n.id] = { x: n.x, y: n.y };
    });
    return initial;
  });

  const draggingNodeRef = useRef<string | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  // Sync node positions when nodes prop changes
  useEffect(() => {
    setNodePositions((prev) => {
      const updated = { ...prev };
      nodes.forEach((n) => {
        if (!updated[n.id]) {
          updated[n.id] = { x: n.x, y: n.y };
        }
      });
      return updated;
    });
  }, [nodes]);

  // Audio timeline playback simulation
  useEffect(() => {
    let interval: any = null;
    if (isPlaying) {
      interval = setInterval(() => {
        setCurrentTimeSec((t) => {
          if (t >= totalDurationSec) {
            setIsPlaying(false);
            return 0;
          }
          return t + 1;
        });
      }, 1000);
    }
    return () => clearInterval(interval);
  }, [isPlaying]);

  const toggleFilter = (type: NodeType) => {
    setActiveFilters((prev) => {
      const next = { ...prev, [type]: !prev[type] };
      onTriggerNotification(`Toggled filter for ${type}: ${next[type] ? 'Visible' : 'Hidden'}`);
      return next;
    });
  };

  const handleMouseDown = (nodeId: string) => {
    draggingNodeRef.current = nodeId;
    onSelectNode(nodeId);
  };

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!draggingNodeRef.current || !svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    const scaleX = 600 / rect.width;
    const scaleY = 400 / rect.height;
    const newX = Math.max(30, Math.min(570, (e.clientX - rect.left) * scaleX));
    const newY = Math.max(30, Math.min(370, (e.clientY - rect.top) * scaleY));

    setNodePositions((prev) => ({
      ...prev,
      [draggingNodeRef.current!]: { x: newX, y: newY }
    }));
  };

  const handleMouseUp = () => {
    draggingNodeRef.current = null;
  };

  const selectedNode = nodes.find((n) => n.id === selectedNodeId) || nodes[2];

  // Helper formatting for seconds to MM:SS
  const formatTime = (secs: number) => {
    const m = Math.floor(secs / 60);
    const s = Math.floor(secs % 60);
    return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
  };

  const handleScrubClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const clickRatio = (e.clientX - rect.left) / rect.width;
    const newSec = Math.floor(clickRatio * totalDurationSec);
    setCurrentTimeSec(newSec);
    onTriggerNotification(`Audio scrubber indexed to T = ${formatTime(newSec)}`);
  };

  const posIssue = nodePositions['issue-surplus'] || { x: 300, y: 200 };
  const posComp = nodePositions['pos-comp'] || { x: 200, y: 135 };
  const posHousing = nodePositions['pos-housing'] || { x: 400, y: 135 };
  const posAlex = nodePositions['agent-alex'] || { x: 88, y: 91 };
  const posMaria = nodePositions['agent-maria'] || { x: 510, y: 91 };
  const posAcad = nodePositions['concept-academic'] || { x: 100, y: 235 };
  const posHouseInsec = nodePositions['concept-housing-insecurity'] || { x: 495, y: 235 };

  return (
    <section className="flex flex-col gap-3">
      <div className="bg-surface-container-low rounded-lg p-3 shadow-md border border-outline-variant/30 flex flex-col gap-2">
        {/* Multi-Tab Analysis Buffer Bar */}
        <div className="flex items-center justify-between bg-surface-container-lowest p-1 rounded border border-outline-variant/40">
          <div className="flex items-center gap-1 overflow-x-auto">
            <button
              onClick={() => {
                setActiveTab('run104');
                onChangeRunTitle('Run #104 [Budget Debate 2026]');
              }}
              className={`flex items-center gap-1.5 px-2.5 py-1 rounded font-label-mono-xs text-[11px] whitespace-nowrap transition-colors ${
                activeTab === 'run104'
                  ? 'bg-surface-container text-secondary font-semibold border-b border-secondary'
                  : 'hover:bg-surface-container-high text-on-surface-variant'
              }`}
            >
              <span className="w-1.5 h-1.5 rounded-full bg-secondary"></span>
              <span>[Run #104: Budget Debate (Active)]</span>
            </button>

            <button
              onClick={() => {
                setActiveTab('run103');
                onChangeRunTitle('Run #103 [Greek Parliament 2025]');
              }}
              className={`flex items-center gap-1 px-2.5 py-1 rounded font-label-mono-xs text-[11px] whitespace-nowrap transition-colors ${
                activeTab === 'run103'
                  ? 'bg-surface-container text-primary font-semibold border-b border-primary'
                  : 'hover:bg-surface-container-high text-on-surface-variant'
              }`}
            >
              <span className="w-1.5 h-1.5 rounded-full bg-primary"></span>
              <span>[Run #103: Greek Parliament]</span>
            </button>

            <button
              onClick={() => {
                setActiveTab('overlay');
                onChangeRunTitle('Comparative Overlay: #104 vs #103');
              }}
              className={`flex items-center gap-1 px-2.5 py-1 rounded font-label-mono-xs text-[11px] whitespace-nowrap transition-colors ${
                activeTab === 'overlay'
                  ? 'bg-surface-container text-tertiary font-semibold border-b border-tertiary'
                  : 'hover:bg-surface-container-high text-on-surface-variant'
              }`}
            >
              <span className="w-1.5 h-1.5 rounded-full bg-tertiary"></span>
              <span>[Comparative Overlay: #104 vs #103]</span>
            </button>
          </div>

          <button
            onClick={() => onTriggerNotification('Created temporary buffer tab: [Draft #105 Workspace]')}
            className="w-6 h-6 rounded bg-surface-container hover:bg-surface-bright flex items-center justify-center text-primary text-[14px] shrink-0 font-bold"
            title="Open New Graph Buffer Tab"
          >
            +
          </button>
        </div>

        {/* Graph Viewport Controls & Micro-Ontology Filter Toolbar */}
        <div className="flex items-center justify-between gap-2 flex-wrap bg-surface-container-lowest/80 p-2 rounded border border-outline-variant/30">
          {/* W3C Micro-Ontology Filter Chips */}
          <div className="flex items-center gap-1 flex-wrap">
            <span className="font-label-mono-xs text-[9px] text-outline uppercase tracking-wider">Filters:</span>

            <span
              onClick={() => toggleFilter('ibis:Issue')}
              className={`px-1.5 py-0.5 rounded font-label-mono-xs text-[10px] cursor-pointer border flex items-center gap-1 transition-opacity ${
                activeFilters['ibis:Issue']
                  ? 'bg-surface-container text-amber-300 border-amber-300/30'
                  : 'opacity-40 bg-surface-container line-through text-outline'
              }`}
            >
              <span className="w-2 h-2 rounded-full bg-amber-400"></span>
              <span>🟡 ibis:Issue</span>
            </span>

            <span
              onClick={() => toggleFilter('ibis:Position')}
              className={`px-1.5 py-0.5 rounded font-label-mono-xs text-[10px] cursor-pointer border flex items-center gap-1 transition-opacity ${
                activeFilters['ibis:Position']
                  ? 'bg-surface-container text-secondary border-secondary/30'
                  : 'opacity-40 bg-surface-container line-through text-outline'
              }`}
            >
              <span className="w-2 h-2 rounded-full bg-secondary"></span>
              <span>🟢 ibis:Position</span>
            </span>

            <span
              onClick={() => toggleFilter('ibis:rebuts')}
              className={`px-1.5 py-0.5 rounded font-label-mono-xs text-[10px] cursor-pointer border flex items-center gap-1 transition-opacity ${
                activeFilters['ibis:rebuts']
                  ? 'bg-surface-container text-rose-300 border-rose-400/30'
                  : 'opacity-40 bg-surface-container line-through text-outline'
              }`}
            >
              <span className="w-2 h-2 rounded-full bg-rose-400"></span>
              <span>🔴 ibis:rebuts</span>
            </span>

            <span
              onClick={() => toggleFilter('schema:Person')}
              className={`px-1.5 py-0.5 rounded font-label-mono-xs text-[10px] cursor-pointer border flex items-center gap-1 transition-opacity ${
                activeFilters['schema:Person']
                  ? 'bg-surface-container text-primary border-primary/30'
                  : 'opacity-40 bg-surface-container line-through text-outline'
              }`}
            >
              <span className="w-2 h-2 rounded-full bg-primary"></span>
              <span>🔵 schema:Person</span>
            </span>

            <span
              onClick={() => toggleFilter('skos:Concept')}
              className={`px-1.5 py-0.5 rounded font-label-mono-xs text-[10px] cursor-pointer border flex items-center gap-1 transition-opacity ${
                activeFilters['skos:Concept']
                  ? 'bg-surface-container text-tertiary border-tertiary/30'
                  : 'opacity-40 bg-surface-container line-through text-outline'
              }`}
            >
              <span className="w-2 h-2 rounded-full bg-tertiary"></span>
              <span>🟣 skos:Concept</span>
            </span>
          </div>

          {/* Layout & Physics Options */}
          <div className="flex items-center gap-1 ml-auto">
            <button
              onClick={() => setLayoutMode('force')}
              className={`px-2 py-0.5 rounded font-label-mono-xs text-[10px] transition-colors ${
                layoutMode === 'force'
                  ? 'bg-surface-container text-primary border border-primary/20'
                  : 'text-on-surface-variant hover:bg-surface-container'
              }`}
            >
              Force-Directed
            </button>

            <button
              onClick={() => setLayoutMode('hierarchical')}
              className={`px-2 py-0.5 rounded font-label-mono-xs text-[10px] transition-colors ${
                layoutMode === 'hierarchical'
                  ? 'bg-surface-container text-primary border border-primary/20'
                  : 'text-on-surface-variant hover:bg-surface-container'
              }`}
            >
              Hierarchical
            </button>

            <button
              onClick={() => setMentalToolActive(!mentalToolActive)}
              className={`px-2 py-0.5 rounded font-label-mono-xs text-[10px] border font-semibold flex items-center gap-1 transition-all ${
                mentalToolActive
                  ? 'bg-tertiary-container/30 text-tertiary border-tertiary shadow-[0_0_6px_#ce9bff]'
                  : 'bg-surface-container text-outline border-outline-variant/40'
              }`}
              title="Mental-Tool Trajectory Overlay Active"
            >
              <span>🧠 Mental-Tool Overlay (MT_k): {mentalToolActive ? 'Active' : 'Off'}</span>
            </button>

            <button
              onClick={() => {
                setNodePositions({
                  'issue-surplus': { x: 300, y: 200 },
                  'pos-comp': { x: 200, y: 135 },
                  'pos-housing': { x: 400, y: 135 },
                  'agent-alex': { x: 88, y: 91 },
                  'agent-maria': { x: 510, y: 91 },
                  'concept-academic': { x: 100, y: 235 },
                  'concept-housing-insecurity': { x: 495, y: 235 }
                });
                onTriggerNotification('Recentered topology spring layout');
              }}
              className="p-1 rounded bg-surface-container text-on-surface-variant hover:text-on-surface"
              title="Center Topology"
            >
              <span className="material-symbols-outlined text-[14px]">center_focus_strong</span>
            </button>

            <button
              onClick={onFullscreenToggle}
              className="p-1 rounded bg-surface-container text-on-surface-variant hover:text-on-surface"
              title="Fullscreen Physics"
            >
              <span className="material-symbols-outlined text-[14px]">fullscreen</span>
            </button>
          </div>
        </div>

        {/* Interactive Force-Directed Topology Canvas (SVG Model) */}
        <div className="relative w-full h-[410px] bg-surface-container-lowest rounded-lg border border-outline-variant/30 overflow-hidden select-none">
          {/* Background Dot Grid */}
          <div
            className="absolute inset-0 opacity-20 pointer-events-none"
            style={{
              backgroundImage: 'radial-gradient(#8ed5ff 1px, transparent 1px)',
              backgroundSize: '16px 16px'
            }}
          />

          <svg
            ref={svgRef}
            className="w-full h-full cursor-crosshair"
            viewBox="0 0 600 400"
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onMouseLeave={handleMouseUp}
          >
            <defs>
              <marker id="arrow-cyan" markerHeight="6" markerWidth="6" orient="auto" refX="22" refY="5" viewBox="0 0 10 10">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#8ed5ff" />
              </marker>
              <marker id="arrow-rebut" markerHeight="7" markerWidth="7" orient="auto" refX="22" refY="5" viewBox="0 0 10 10">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#ffb4ab" />
              </marker>
              <marker id="arrow-green" markerHeight="6" markerWidth="6" orient="auto" refX="22" refY="5" viewBox="0 0 10 10">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#45dfa4" />
              </marker>
              <marker id="arrow-purple" markerHeight="6" markerWidth="6" orient="auto" refX="22" refY="5" viewBox="0 0 10 10">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#ce9bff" />
              </marker>
              <marker id="arrow-reframe" markerHeight="7" markerWidth="7" orient="auto" refX="22" refY="5" viewBox="0 0 10 10">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#fbbf24" />
              </marker>
              <filter height="140%" id="glow-amber" width="140%" x="-20%" y="-20%">
                <feGaussianBlur result="blur" stdDeviation="3" />
                <feComposite in="SourceGraphic" in2="blur" operator="over" />
              </filter>
            </defs>

            {/* Graph Edges */}
            {/* 1. Comp -> Issue (ibis:respondsTo) */}
            {activeFilters['ibis:Position'] && activeFilters['ibis:Issue'] && (
              <g>
                <path
                  d={`M ${posComp.x + 10},${posComp.y + 5} Q ${(posComp.x + posIssue.x) / 2},${(posComp.y + posIssue.y) / 2 + 15} ${posIssue.x - 10},${posIssue.y - 10}`}
                  fill="none"
                  markerEnd="url(#arrow-green)"
                  opacity="0.6"
                  stroke="#45dfa4"
                  strokeWidth="1.8"
                />
                <text fill="#8ed5ff" fontFamily="JetBrains Mono" fontSize="9" opacity="0.6" textAnchor="middle" x={(posComp.x + posIssue.x) / 2 - 10} y={(posComp.y + posIssue.y) / 2 + 5}>
                  ibis:respondsTo
                </text>
              </g>
            )}

            {/* 2. Housing -> Issue (ibis:respondsTo) */}
            {activeFilters['ibis:Position'] && activeFilters['ibis:Issue'] && (
              <g>
                <path
                  d={`M ${posHousing.x - 10},${posHousing.y + 5} Q ${(posHousing.x + posIssue.x) / 2},${(posHousing.y + posIssue.y) / 2 + 15} ${posIssue.x + 10},${posIssue.y - 10}`}
                  fill="none"
                  markerEnd="url(#arrow-cyan)"
                  opacity="0.6"
                  stroke="#8ed5ff"
                  strokeWidth="1.8"
                />
                <text fill="#8ed5ff" fontFamily="JetBrains Mono" fontSize="9" opacity="0.6" textAnchor="middle" x={(posHousing.x + posIssue.x) / 2 + 10} y={(posHousing.y + posIssue.y) / 2 + 5}>
                  ibis:respondsTo
                </text>
              </g>
            )}

            {/* 3. Conflict Link: ibis:rebuts [0.85] (Housing -> Comp) */}
            {activeFilters['ibis:rebuts'] && activeFilters['ibis:Position'] && (
              <g>
                <path
                  d={`M ${posHousing.x - 20},${posHousing.y - 15} C ${(posHousing.x + posComp.x) / 2 + 30},55 ${(posHousing.x + posComp.x) / 2 - 30},55 ${posComp.x + 20},${posComp.y - 15}`}
                  fill="none"
                  markerEnd="url(#arrow-rebut)"
                  stroke="#ffb4ab"
                  strokeDasharray="4 2"
                  strokeWidth="2.5"
                />
                <rect fill="#161b29" height="16" rx="3" stroke="#ffb4ab" strokeWidth="0.5" width="112" x={(posHousing.x + posComp.x) / 2 - 56} y="60" />
                <text fill="#ffb4ab" fontFamily="JetBrains Mono" fontSize="9" fontWeight="600" textAnchor="middle" x={(posHousing.x + posComp.x) / 2} y="72">
                  ibis:rebuts [0.85]
                </text>
              </g>
            )}

            {/* 4. Mental Tool Trajectory: MT_k ibis:reframes (Concept Housing -> Issue) */}
            {mentalToolActive && activeFilters['skos:Concept'] && activeFilters['ibis:Issue'] && (
              <g>
                <path
                  d={`M ${posHouseInsec.x - 25},${posHouseInsec.y - 10} C 410,255 350,230 ${posIssue.x + 15},${posIssue.y + 8}`}
                  fill="none"
                  filter="url(#glow-amber)"
                  markerEnd="url(#arrow-reframe)"
                  stroke="#fbbf24"
                  strokeWidth="2.5"
                />
                <rect fill="#090e1b" height="16" rx="3" stroke="#fbbf24" strokeWidth="1" width="155" x="345" y="248" />
                <text fill="#fbbf24" fontFamily="JetBrains Mono" fontSize="8.5" fontWeight="700" textAnchor="middle" x="422" y="259">
                  ⚡ MT_k: ibis:reframes
                </text>
              </g>
            )}

            {/* 5. Attribution edges */}
            {activeFilters['schema:Person'] && activeFilters['ibis:Position'] && (
              <g>
                <path
                  d={`M ${posComp.x},${posComp.y - 10} Q ${(posComp.x + posAlex.x) / 2},${posAlex.y + 15} ${posAlex.x + 22},${posAlex.y}`}
                  fill="none"
                  markerEnd="url(#arrow-cyan)"
                  opacity="0.5"
                  stroke="#8ed5ff"
                  strokeWidth="1"
                />
                <text fill="#bdc8d1" fontFamily="JetBrains Mono" fontSize="8" opacity="0.6" textAnchor="middle" x="145" y="100">
                  prov:wasAttributedTo
                </text>

                <path
                  d={`M ${posHousing.x},${posHousing.y - 10} Q ${(posHousing.x + posMaria.x) / 2},${posMaria.y + 15} ${posMaria.x - 20},${posMaria.y}`}
                  fill="none"
                  markerEnd="url(#arrow-cyan)"
                  opacity="0.5"
                  stroke="#8ed5ff"
                  strokeWidth="1"
                />
                <text fill="#bdc8d1" fontFamily="JetBrains Mono" fontSize="8" opacity="0.6" textAnchor="middle" x="455" y="100">
                  prov:wasAttributedTo
                </text>
              </g>
            )}

            {/* 6. Concept edges */}
            {activeFilters['skos:Concept'] && activeFilters['ibis:Position'] && (
              <g>
                <path
                  d={`M ${posAcad.x + 20},${posAcad.y - 15} Q 150,180 ${posComp.x - 15},${posComp.y + 15}`}
                  fill="none"
                  markerEnd="url(#arrow-purple)"
                  opacity="0.6"
                  stroke="#ce9bff"
                  strokeWidth="1.2"
                />
                <text fill="#ce9bff" fontFamily="JetBrains Mono" fontSize="8" opacity="0.6" x="130" y="180">
                  skos:related
                </text>

                <path
                  d={`M ${posHouseInsec.x - 25},${posHouseInsec.y - 15} Q 440,180 ${posHousing.x + 15},${posHousing.y + 15}`}
                  fill="none"
                  markerEnd="url(#arrow-purple)"
                  opacity="0.6"
                  stroke="#ce9bff"
                  strokeWidth="1.2"
                />
                <text fill="#ce9bff" fontFamily="JetBrains Mono" fontSize="8" opacity="0.6" x="445" y="180">
                  skos:related
                </text>
              </g>
            )}

            {/* ======================= NODES ======================= */}

            {/* 1. 🟡 ibis:Issue: Surplus Allocation 2026 */}
            {activeFilters['ibis:Issue'] && (
              <g
                className="cursor-pointer group"
                onMouseDown={() => handleMouseDown('issue-surplus')}
              >
                <circle cx={posIssue.x} cy={posIssue.y} fill="#fbbf24" fillOpacity="0.25" r="26" stroke="#fbbf24" strokeWidth="2" />
                <circle cx={posIssue.x} cy={posIssue.y} fill="#fbbf24" r="14" />
                <text fill="#090e1b" fontFamily="Space Grotesk" fontSize="9" fontWeight="700" textAnchor="middle" x={posIssue.x} y={posIssue.y + 4}>
                  ISSUE
                </text>
                <rect fill="#161b29" height="18" rx="3" stroke="#fbbf24" strokeWidth="0.8" width="140" x={posIssue.x - 70} y={posIssue.y + 26} />
                <text fill="#fbbf24" fontFamily="JetBrains Mono" fontSize="9" fontWeight="600" textAnchor="middle" x={posIssue.x} y={posIssue.y + 38}>
                  Surplus Allocation 2026
                </text>
              </g>
            )}

            {/* 2. 🟢 ibis:Position: Prioritize Computing Labs */}
            {activeFilters['ibis:Position'] && (
              <g
                className={`cursor-pointer transition-opacity ${selectedNodeId === 'pos-comp' ? 'opacity-100' : 'opacity-80 hover:opacity-100'}`}
                onMouseDown={() => handleMouseDown('pos-comp')}
              >
                <circle cx={posComp.x} cy={posComp.y} fill="#45dfa4" fillOpacity="0.25" r="20" stroke="#45dfa4" strokeWidth={selectedNodeId === 'pos-comp' ? 3 : 2} />
                <circle cx={posComp.x} cy={posComp.y} fill="#45dfa4" r="10" />
                <rect fill="#161b29" height="18" rx="3" stroke="#45dfa4" strokeWidth="0.8" width="150" x={posComp.x - 75} y={posComp.y + 21} />
                <text fill="#45dfa4" fontFamily="JetBrains Mono" fontSize="9" fontWeight="500" textAnchor="middle" x={posComp.x} y={posComp.y + 33}>
                  Prioritize Computing Labs
                </text>
              </g>
            )}

            {/* 3. 🔴 ibis:Position: Subsidize Student Housing */}
            {activeFilters['ibis:Position'] && (
              <g
                className="cursor-pointer"
                onMouseDown={() => handleMouseDown('pos-housing')}
              >
                <circle cx={posHousing.x} cy={posHousing.y} fill="#ffb4ab" fillOpacity="0.15" r="26" stroke="#ffb4ab" strokeDasharray="3 3" strokeWidth="2.5" />
                <circle cx={posHousing.x} cy={posHousing.y} fill="#ffb4ab" fillOpacity="0.35" r="18" stroke="#ffb4ab" strokeWidth="2" />
                <circle cx={posHousing.x} cy={posHousing.y} fill="#ffb4ab" r="10" />
                <rect fill="#161b29" height="18" rx="3" stroke="#ffb4ab" strokeWidth="1.2" width="150" x={posHousing.x - 75} y={posHousing.y + 21} />
                <text fill="#ffb4ab" fontFamily="JetBrains Mono" fontSize="9" fontWeight="600" textAnchor="middle" x={posHousing.x} y={posHousing.y + 33}>
                  Subsidize Student Housing
                </text>
              </g>
            )}

            {/* 4. 🔵 schema:Person / prov:Agent Nodes */}
            {activeFilters['schema:Person'] && (
              <>
                <g
                  className="cursor-pointer opacity-90"
                  onMouseDown={() => handleMouseDown('agent-alex')}
                >
                  <rect fill="#161b29" height="22" rx="4" stroke="#8ed5ff" strokeWidth="1" width="85" x={posAlex.x - 43} y={posAlex.y - 11} />
                  <circle cx={posAlex.x - 30} cy={posAlex.y} fill="#8ed5ff" r="5" />
                  <text fill="#dee2f5" fontFamily="JetBrains Mono" fontSize="9" x={posAlex.x - 18} y={posAlex.y + 3}>
                    Rep. Alex
                  </text>
                </g>

                <g
                  className="cursor-pointer opacity-90"
                  onMouseDown={() => handleMouseDown('agent-maria')}
                >
                  <rect fill="#161b29" height="22" rx="4" stroke="#8ed5ff" strokeWidth="1" width="90" x={posMaria.x - 45} y={posMaria.y - 11} />
                  <circle cx={posMaria.x - 32} cy={posMaria.y} fill="#8ed5ff" r="5" />
                  <text fill="#dee2f5" fontFamily="JetBrains Mono" fontSize="9" x={posMaria.x - 20} y={posMaria.y + 3}>
                    Rep. Maria
                  </text>
                </g>
              </>
            )}

            {/* 5. 🟣 skos:Concept Nodes */}
            {activeFilters['skos:Concept'] && (
              <>
                <g
                  className="cursor-pointer"
                  onMouseDown={() => handleMouseDown('concept-housing-insecurity')}
                >
                  <circle cx={posHouseInsec.x} cy={posHouseInsec.y} fill="#ce9bff" r="9" stroke="#fbbf24" strokeWidth="1.5" />
                  <text fill="#ce9bff" fontFamily="JetBrains Mono" fontSize="9" fontWeight="600" textAnchor="middle" x={posHouseInsec.x} y={posHouseInsec.y + 19}>
                    Housing Insecurity 40%
                  </text>
                </g>

                <g
                  className="cursor-pointer opacity-80"
                  onMouseDown={() => handleMouseDown('concept-academic')}
                >
                  <circle cx={posAcad.x} cy={posAcad.y} fill="#ce9bff" r="8" />
                  <text fill="#ce9bff" fontFamily="JetBrains Mono" fontSize="9" textAnchor="middle" x={posAcad.x} y={posAcad.y + 19}>
                    Academic Output
                  </text>
                </g>
              </>
            )}
          </svg>

          {/* Floating Node Details HUD (Selected Node Inspection) */}
          <div className="absolute bottom-2 left-2 right-2 bg-surface-container/95 backdrop-blur-md rounded-lg p-2.5 shadow-2xl border border-error/40 flex flex-col gap-1.5 text-on-surface">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className="w-2.5 h-2.5 rounded-full bg-error animate-pulse"></span>
                <span className="font-headline-sm text-[13px] font-semibold text-error">
                  Inspected: aif:I-node {selectedNode.uri}
                </span>
                <span className="px-1.5 py-0.5 rounded bg-surface-container-lowest font-label-mono-xs text-[9px] text-outline">
                  {selectedNode.type}
                </span>
              </div>
              <div className="flex items-center gap-2 font-label-mono-xs text-[10px]">
                <span className="text-outline">
                  Deg (in/out): <strong className="text-primary font-bold">{selectedNode.degreeIn} / {selectedNode.degreeOut}</strong>
                </span>
                <span className="text-outline">
                  Betweenness: <strong className="text-secondary font-bold">{selectedNode.betweenness}</strong>
                </span>
              </div>
            </div>

            {/* Verbatim Claim Text & Evidentiary Grounding */}
            <div className="p-1.5 rounded bg-surface-container-lowest border border-outline-variant/30 font-label-mono-xs text-[10px]">
              <div className="text-on-surface-variant">
                <span className="text-primary font-medium">aif:claimText:</span>{' '}
                <em>"{selectedNode.claimText || selectedNode.label}"</em>
              </div>
              <div className="text-[9px] text-secondary flex items-center gap-1.5 mt-0.5">
                <span className="material-symbols-outlined text-[12px]">verified</span>
                <span>Grounding Path: {selectedNode.groundingPath || '[Turn Diarization] → [Inv I-IV Validated]'}</span>
              </div>
            </div>
          </div>
        </div>

        {/* Synced Media Ground Truth Scrub Bar (RAF Time-Indexed) */}
        <div className="bg-surface-container-lowest rounded-lg p-2.5 flex flex-col gap-2 border border-outline-variant/30">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-1.5">
              <span className="material-symbols-outlined text-error text-[16px]">sync_alt</span>
              <span className="font-label-mono-xs text-[11px] text-on-surface font-semibold">
                Synced Ground Truth Timeline (A/V & Diarization)
              </span>
            </div>
            <div className="flex items-center gap-2">
              <span className="px-1.5 py-0.5 rounded bg-primary/10 text-primary border border-primary/20 font-label-mono-xs text-[9px] font-bold">
                RAF-Synced Interval Buffer (Debounced)
              </span>
              <span className="font-label-mono-xs text-[10px] text-error font-bold bg-error/10 px-2 py-0.5 rounded border border-error/20">
                T = {formatTime(currentTimeSec)} / {formatTime(totalDurationSec)}
              </span>
              <button
                onClick={() => setIsPlaying(!isPlaying)}
                className="w-6 h-6 rounded bg-surface-container hover:bg-surface-bright flex items-center justify-center text-primary text-[14px]"
                title={isPlaying ? 'Pause playback' : 'Play timeline stream'}
              >
                <span className="material-symbols-outlined text-[14px]">
                  {isPlaying ? 'pause' : 'play_arrow'}
                </span>
              </button>
            </div>
          </div>

          {/* Interactive Time Scrub Line */}
          <div
            onClick={handleScrubClick}
            className="relative w-full bg-surface-container-highest h-2 rounded-full overflow-hidden cursor-pointer group"
          >
            <div
              className="bg-error h-full rounded-full transition-all duration-300"
              style={{ width: `${(currentTimeSec / totalDurationSec) * 100}%` }}
            />
          </div>

          {/* Time-Linked Speech Turn Card */}
          <div className="p-2 rounded bg-surface-container flex items-start gap-2 font-body-sm text-[11px] border border-outline-variant/30">
            <span className="material-symbols-outlined text-secondary text-[16px] mt-0.5 shrink-0">
              record_voice_over
            </span>
            <div className="flex-1">
              <div className="flex items-center justify-between">
                <span className="font-label-mono-xs text-[11px] text-primary font-bold">
                  {selectedNode.speaker || 'Representative Maria · ex:SpeechAct_0412'}
                </span>
                <span className="font-label-mono-xs text-[9px] text-secondary font-semibold bg-secondary/10 px-1.5 py-0.2 rounded border border-secondary/20">
                  ex:durationSeconds: {selectedNode.durationSec || '24.8'}s
                </span>
              </div>
              <div className="flex items-center gap-2 mt-0.5 font-label-mono-xs text-[9px] text-outline">
                <span>
                  ibis:asserts <strong className="text-error">{selectedNode.uri}</strong>
                </span>
                <span>· Conf: 0.96</span>
                <span>· Audio Chunk {selectedNode.audioChunk || '00:14:28 - 00:14:52'}</span>
              </div>
              <p className="text-on-surface-variant italic mt-1 leading-snug">
                "{selectedNode.quote || 'We cannot sanction another hardware upgrade when 40% of graduate assistants spend over half their stipend on dorm vouchers.'}"
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
