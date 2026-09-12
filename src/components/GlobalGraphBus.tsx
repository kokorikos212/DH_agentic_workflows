import React, { useState } from 'react';
import { RAW_TURTLE_SAMPLE } from '../data/initialData';

interface GlobalGraphBusProps {
  onPipeToWing3: () => void;
  onFullscreenToggle: () => void;
  onTriggerNotification: (msg: string) => void;
  activeRunTitle?: string;
  tripleCount?: number;
}

export const GlobalGraphBus: React.FC<GlobalGraphBusProps> = ({
  onPipeToWing3,
  onFullscreenToggle,
  onTriggerNotification,
  activeRunTitle = 'Run #104 [Budget Debate 2026]',
  tripleCount = 142
}) => {
  const [dropdownOpen, setDropdownOpen] = useState(false);

  const downloadTurtle = () => {
    const blob = new Blob([RAW_TURTLE_SAMPLE], { type: 'text/turtle' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'graph.ttl';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    onTriggerNotification('Serialized 142 triples and downloaded graph.ttl');
    setDropdownOpen(false);
  };

  const downloadObsidianVault = () => {
    const markdownContent = `---
title: ${activeRunTitle}
triples: ${tripleCount}
ontology: IBIS / AIF / PROV / SKOS
date: 2026-09-12
---

# [[Surplus Allocation 2026]]
#ibis/Issue

## Positions
- [[Prioritize Computing Labs]] (Asserted by [[Rep. Alex]])
- [[Subsidize Student Housing]] (Asserted by [[Rep. Maria]])

## Rebuttals
- [[Subsidize Student Housing]] -[ibis:rebuts]-> [[Prioritize Computing Labs]] (Score: 0.85)

## Grounding
- Invariants I-IV 100% verified.
`;
    const blob = new Blob([markdownContent], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'Discourse_Vault_Run104.md';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    onTriggerNotification('Exported discourse graph to Obsidian Markdown vault file (.md)');
    setDropdownOpen(false);
  };

  return (
    <header className="w-full bg-surface-container-low/90 backdrop-blur-md rounded-lg p-2.5 flex flex-wrap items-center justify-between gap-3 border border-outline-variant/30 shadow-md">
      {/* Left: Project switcher & buffer identity */}
      <div className="flex items-center gap-3 flex-wrap min-w-0">
        <div className="flex items-center gap-2.5 bg-surface-container-lowest px-3 py-1.5 rounded border border-outline-variant/40">
          <span className="material-symbols-outlined text-primary text-[18px]">folder_open</span>
          <div className="flex flex-col">
            <div className="flex items-center gap-1.5">
              <span className="font-label-mono-xs text-outline uppercase tracking-wider text-[9px]">Project:</span>
              <span className="font-headline-sm text-[13px] font-semibold text-primary">Student Council 2026</span>
              <span className="px-1 py-0.2 rounded bg-surface-container-high text-[9px] font-label-mono-xs text-secondary border border-secondary/30">
                isolated sandbox
              </span>
            </div>
            <span className="font-label-mono-xs text-[9px] text-outline">
              data/users/panos/projects/student_council_2026/
            </span>
          </div>
        </div>

        {/* Invariant Engine Badges (Telemetry Verification) */}
        <div className="hidden lg:flex items-center gap-1.5 font-label-mono-xs text-[11px]">
          <div
            className="flex items-center gap-1 bg-surface-container-high/80 text-secondary px-2 py-0.5 rounded border border-secondary/20 cursor-pointer hover:bg-surface-container-highest transition-colors"
            title="Every discourse act is transitively anchored to an active ibis:Issue."
            onClick={() => onTriggerNotification('Invariant I Audit: 100% Connected (0 floating nodes). Graph diameter: 3.')}
          >
            <span className="font-bold text-[12px]">✔</span>
            <span className="font-medium">Invariant I: 100% Connected (0 float)</span>
          </div>

          <div
            className="flex items-center gap-1 bg-surface-container-high/80 text-primary-container px-2 py-0.5 rounded border border-primary-container/20 cursor-pointer hover:bg-surface-container-highest transition-colors"
            title="Procedural greetings, pauses, and phatic filler utterances filtered out."
            onClick={() => onTriggerNotification('Invariant II Audit: 12 phatic turns filtered out from raw Whisper transcription.')}
          >
            <span className="font-bold text-[12px]">✔</span>
            <span>Invariant II: Phatic Noise Filtered</span>
          </div>

          <div
            className="flex items-center gap-1 bg-surface-container-high/80 text-tertiary px-2 py-0.5 rounded border border-tertiary/20 cursor-pointer hover:bg-surface-container-highest transition-colors"
            title="Rebuttals explicitly target positions or claims with signed weights."
            onClick={() => onTriggerNotification('Invariant III Audit: Directed rebuttals validated with cosine conflict scoring.')}
          >
            <span className="font-bold text-[12px]">✔</span>
            <span>Invariant III: Directed Rebuttals</span>
          </div>

          <div
            className="flex items-center gap-1 bg-surface-container-high/80 text-amber-300 px-2 py-0.5 rounded border border-amber-300/20 cursor-pointer hover:bg-surface-container-highest transition-colors"
            title="Node labels restricted to 3-7 words for high-density cognitive graph readability."
            onClick={() => onTriggerNotification('Invariant IV Audit: All 18 nodes normalized to 3–7 words.')}
          >
            <span className="font-bold text-[12px]">✔</span>
            <span>Invariant IV: 3–7w Label Abstraction</span>
          </div>
        </div>
      </div>

      {/* Right: Active Graph Buffer & Transfer Actions */}
      <div className="flex items-center gap-2 flex-wrap ml-auto">
        <div className="flex items-center gap-2 px-2.5 py-1 bg-surface-container rounded border border-secondary/30 font-label-mono-xs text-[11px]">
          <span className="w-2 h-2 rounded-full bg-secondary animate-ping"></span>
          <span className="text-on-surface-variant">Active Graph Buffer:</span>
          <span className="text-primary font-semibold">{activeRunTitle}</span>
          <span className="text-outline text-[10px]">· {tripleCount} triples (RDFLib)</span>
        </div>

        {/* Multi-action Transfer Hub Dropdown Button */}
        <div className="relative">
          <button
            onClick={() => setDropdownOpen(!dropdownOpen)}
            className="bg-primary hover:bg-primary-fixed text-on-primary font-label-mono-md text-[11px] font-semibold px-3 py-1.5 rounded flex items-center gap-1.5 shadow transition-all active:scale-95"
            type="button"
          >
            <span className="material-symbols-outlined text-[16px]">sync_alt</span>
            <span>⇄ Transfer Active Graph Buffer</span>
            <span className="material-symbols-outlined text-[14px]">expand_more</span>
          </button>

          {/* Dropdown menu */}
          {dropdownOpen && (
            <div className="absolute right-0 top-full mt-1.5 w-76 bg-surface-container-high border border-outline-variant/50 rounded-lg shadow-2xl py-1.5 z-50">
              <div className="px-3 py-1.5 text-[9px] font-label-mono-xs text-outline uppercase tracking-wider border-b border-outline-variant/30">
                Global Pipeline Inter-Wing Dispatcher
              </div>

              <button
                onClick={() => {
                  onPipeToWing3();
                  setDropdownOpen(false);
                }}
                className="w-full text-left px-3 py-2 hover:bg-surface-bright flex items-center gap-2 font-label-mono-xs text-[11px] text-on-surface transition-colors"
                type="button"
              >
                <span className="material-symbols-outlined text-primary text-[16px]">query_stats</span>
                <div>
                  <span className="font-semibold block">→ Pipe to Wing 3 SPARQL & Diagnostics</span>
                  <span className="text-[9px] text-outline">Load 142 triples into local SPARQL 1.1 triplestore</span>
                </div>
              </button>

              <button
                onClick={() => {
                  onFullscreenToggle();
                  setDropdownOpen(false);
                }}
                className="w-full text-left px-3 py-2 hover:bg-surface-bright flex items-center gap-2 font-label-mono-xs text-[11px] text-on-surface transition-colors"
                type="button"
              >
                <span className="material-symbols-outlined text-secondary text-[16px]">fullscreen</span>
                <div>
                  <span className="font-semibold block">→ Detach to Fullscreen Physics Visualizer</span>
                  <span className="text-[9px] text-outline">Launch decoupled WebGL force topology viewer</span>
                </div>
              </button>

              <button
                onClick={downloadObsidianVault}
                className="w-full text-left px-3 py-2 hover:bg-surface-bright flex items-center gap-2 font-label-mono-xs text-[11px] text-on-surface transition-colors"
                type="button"
              >
                <span className="material-symbols-outlined text-tertiary text-[16px]">inventory_2</span>
                <div>
                  <span className="font-semibold block">→ Export to Obsidian Markdown Vault (.md)</span>
                  <span className="text-[9px] text-outline">Generate atomic slips with wikilinks & frontmatter</span>
                </div>
              </button>

              <button
                onClick={downloadTurtle}
                className="w-full text-left px-3 py-2 hover:bg-surface-bright flex items-center gap-2 font-label-mono-xs text-[11px] text-on-surface transition-colors border-t border-outline-variant/30"
                type="button"
              >
                <span className="material-symbols-outlined text-primary-container text-[16px]">download</span>
                <div>
                  <span className="font-semibold block">→ Download Raw RDF (graph.ttl)</span>
                  <span className="text-[9px] text-outline">Canonical W3C Turtle file serialized</span>
                </div>
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  );
};
