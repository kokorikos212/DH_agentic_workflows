import React, { useState } from 'react';
import { ActiveNavTab } from '../types';
import { WELFARE_SPEAKERS, DIVERGENCE_TERMS, SPARQL_PRESETS } from '../data/initialData';

interface ExpandedViewsProps {
  activeTab: ActiveNavTab;
  onSelectNode?: (nodeId: string) => void;
  onTriggerNotification: (msg: string) => void;
}

export const ExpandedViews: React.FC<ExpandedViewsProps> = ({
  activeTab,
  onTriggerNotification
}) => {
  // Consensus screen state
  const [tokenMultiplier, setTokenMultiplier] = useState(0.5);
  const [cyclePenalty, setCyclePenalty] = useState(0.85);
  const [evidenceBonus, setEvidenceBonus] = useState(1.25);

  if (activeTab === 'ingestion') {
    return (
      <div className="w-full space-y-4">
        <div className="bg-surface-container-low rounded-lg p-4 border border-outline-variant/30 flex items-center justify-between">
          <div>
            <h2 className="font-headline-md text-lg font-bold text-on-surface flex items-center gap-2">
              <span className="material-symbols-outlined text-primary">sensors</span>
              Civic Ingestion & Archival Deck (Expanded Analysis)
            </h2>
            <p className="text-on-surface-variant font-label-mono-xs text-xs mt-0.5">
              High-throughput audio diarization, multi-page VLM document digitization, and automated speech act parsing.
            </p>
          </div>
          <div className="flex items-center gap-2 font-label-mono-xs text-xs">
            <span className="px-2.5 py-1 rounded bg-secondary/10 text-secondary border border-secondary/30">
              Whisper Large-v3: GPU cuda:0 (Online)
            </span>
            <span className="px-2.5 py-1 rounded bg-primary/10 text-primary border border-primary/30">
              Bytez Qwen2.5-VL: Attached
            </span>
          </div>
        </div>

        {/* Diarization stream table */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div className="lg:col-span-2 bg-surface-container-lowest rounded-lg border border-outline-variant/30 p-4 space-y-3">
            <div className="flex items-center justify-between border-b border-surface-container pb-2">
              <span className="font-headline-sm text-sm font-semibold text-primary">
                Speech Act Transcriptions (Run #104 Plenary)
              </span>
              <span className="font-label-mono-xs text-xs text-secondary">38 Validated Turns</span>
            </div>

            <div className="space-y-2.5 font-label-mono-xs text-[11px] max-h-[480px] overflow-y-auto pr-1">
              <div className="p-2.5 rounded bg-surface-container/50 border border-outline-variant/20 space-y-1">
                <div className="flex items-center justify-between">
                  <span className="text-primary font-bold">Turn 001 · Council Chair</span>
                  <span className="text-outline">00:00:15 - 00:00:33 (18.2s)</span>
                </div>
                <p className="text-on-surface-variant italic">
                  "Item 4 on the senate docket: deliberating and allocating the 2026 council operational surplus."
                </p>
                <div className="text-[10px] text-amber-300">
                  Asserts: &lt;ex:Issue_Surplus_2026&gt; · Invariant I-IV Verified
                </div>
              </div>

              <div className="p-2.5 rounded bg-surface-container/50 border border-secondary/30 space-y-1">
                <div className="flex items-center justify-between">
                  <span className="text-secondary font-bold">Turn 184 · Representative Alex</span>
                  <span className="text-outline">00:07:12 - 00:07:33 (21.4s)</span>
                </div>
                <p className="text-on-surface-variant italic">
                  "Our machine learning laboratory has a queue wait time of 48 hours for student master theses. Computing equipment is critical."
                </p>
                <div className="text-[10px] text-secondary">
                  Asserts: &lt;ex:Pos_Comp_01&gt; [respondsTo &lt;ex:Issue_Surplus_2026&gt;]
                </div>
              </div>

              <div className="p-2.5 rounded bg-surface-container/50 border border-error/30 space-y-1">
                <div className="flex items-center justify-between">
                  <span className="text-error font-bold">Turn 412 · Representative Maria</span>
                  <span className="text-outline">00:14:28 - 00:14:52 (24.8s)</span>
                </div>
                <p className="text-on-surface-variant italic">
                  "We cannot sanction another hardware upgrade when 40% of graduate assistants spend over half their stipend on dorm vouchers."
                </p>
                <div className="text-[10px] text-rose-400">
                  Asserts: &lt;ex:Pos_Housing_02&gt; [rebuts &lt;ex:Pos_Comp_01&gt; Score: 0.85]
                </div>
              </div>
            </div>
          </div>

          <div className="bg-surface-container-lowest rounded-lg border border-outline-variant/30 p-4 space-y-3">
            <h3 className="font-headline-sm text-sm font-semibold text-secondary">
              VLM OCR Page Inspector
            </h3>
            <div className="p-3 bg-surface-container rounded border border-outline-variant/30 space-y-2 font-label-mono-xs text-xs">
              <div className="text-primary font-semibold">Council_Agenda_2026.pdf</div>
              <div className="text-outline">Page 3 / 8 · Scanned via Bytez Qwen2.5-VL-72B</div>
              <div className="p-2 bg-surface-container-lowest rounded text-[10px] text-on-surface-variant leading-relaxed">
                Fiscal Line 402: Campus Research Equipment ... €80,000<br/>
                Fiscal Line 403: Student Accommodation Support ... €105,000<br/>
                Unallocated Operational Margin ... €185,000
              </div>
              <button
                onClick={() => onTriggerNotification('Re-running VLM table alignment on Council_Agenda_2026.pdf')}
                className="w-full py-1.5 bg-primary text-on-primary font-bold rounded hover:bg-primary-fixed transition-colors text-[11px]"
              >
                Re-Align Document Triples
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (activeTab === 'consensus') {
    const rawOmega = 246.4;
    const computedOmega = (rawOmega * evidenceBonus * cyclePenalty).toFixed(1);
    const mintedTokens = (parseFloat(computedOmega) * tokenMultiplier).toFixed(1);

    return (
      <div className="w-full space-y-4">
        <div className="bg-surface-container-low rounded-lg p-4 border border-outline-variant/30 flex items-center justify-between">
          <div>
            <h2 className="font-headline-md text-lg font-bold text-amber-300 flex items-center gap-2">
              <span className="material-symbols-outlined text-amber-400">toll</span>
              Consensus Economics & Deliberative Welfare Mass (Ω) Engine
            </h2>
            <p className="text-on-surface-variant font-label-mono-xs text-xs mt-0.5">
              Mathematical modeling of discourse surplus, anti-arbitrage cycle damping, and Quadratic Voting dividend minting.
            </p>
          </div>
          <span className="px-2.5 py-1 rounded bg-amber-400/10 text-amber-300 border border-amber-400/30 font-label-mono-xs text-xs font-bold">
            Anti-Arbitrage Proof: Active
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {/* Controls */}
          <div className="bg-surface-container-lowest rounded-lg border border-outline-variant/30 p-4 space-y-4 font-label-mono-xs text-xs">
            <h3 className="font-headline-sm text-sm font-semibold text-primary">Simulation Parameters</h3>

            <div className="space-y-1">
              <div className="flex justify-between text-outline">
                <span>Cycle Penalty (w_cycle):</span>
                <span className="text-secondary font-bold">{cyclePenalty}</span>
              </div>
              <input
                type="range"
                min="0.5"
                max="1.0"
                step="0.05"
                value={cyclePenalty}
                onChange={(e) => setCyclePenalty(parseFloat(e.target.value))}
                className="w-full accent-secondary"
              />
              <span className="text-[10px] text-outline">Suppresses artificial rhetorical feedback loops.</span>
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-outline">
                <span>Evidence Bonus (w_evidence):</span>
                <span className="text-primary font-bold">{evidenceBonus}</span>
              </div>
              <input
                type="range"
                min="1.0"
                max="1.5"
                step="0.05"
                value={evidenceBonus}
                onChange={(e) => setEvidenceBonus(parseFloat(e.target.value))}
                className="w-full accent-primary"
              />
              <span className="text-[10px] text-outline">Rewards empirically grounded claim nodes.</span>
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-outline">
                <span>Token Multiplier (κ):</span>
                <span className="text-amber-300 font-bold">{tokenMultiplier}</span>
              </div>
              <input
                type="range"
                min="0.1"
                max="1.0"
                step="0.1"
                value={tokenMultiplier}
                onChange={(e) => setTokenMultiplier(parseFloat(e.target.value))}
                className="w-full accent-amber-300"
              />
            </div>

            <div className="p-3 bg-surface-container rounded border border-amber-400/30 space-y-1">
              <div className="flex justify-between font-bold">
                <span className="text-on-surface">Total Mass (Ω):</span>
                <span className="text-amber-300">{computedOmega}</span>
              </div>
              <div className="flex justify-between font-bold">
                <span className="text-on-surface">Minted Tokens (S):</span>
                <span className="text-primary">{mintedTokens} QTV</span>
              </div>
            </div>
          </div>

          {/* Speakers Distribution */}
          <div className="lg:col-span-2 bg-surface-container-lowest rounded-lg border border-outline-variant/30 p-4 space-y-3 font-label-mono-xs">
            <h3 className="font-headline-sm text-sm font-semibold text-secondary">
              Quadratic Voting (QV) Weight Allocations (v_i = √S_i)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-surface-container text-outline">
                    <th className="py-2 px-2">Delegate / Faction</th>
                    <th className="py-2 px-2 text-center">Marginal Contribution</th>
                    <th className="py-2 px-2 text-center">Tokens (S_i)</th>
                    <th className="py-2 px-2 text-right">Quadratic Power (v_i)</th>
                  </tr>
                </thead>
                <tbody>
                  {WELFARE_SPEAKERS.map((s, idx) => {
                    const tokens = (s.marginal * parseFloat(mintedTokens)).toFixed(1);
                    const weight = Math.sqrt(parseFloat(tokens)).toFixed(2);
                    return (
                      <tr key={idx} className="border-b border-surface-container/30 hover:bg-surface-container">
                        <td className="py-2.5 px-2 text-primary font-semibold">{s.speaker}</td>
                        <td className="py-2.5 px-2 text-center text-outline">{s.marginal}</td>
                        <td className="py-2.5 px-2 text-center text-amber-300 font-bold">{tokens}</td>
                        <td className="py-2.5 px-2 text-right text-secondary font-bold text-sm">{weight}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="p-3 bg-surface-container/50 rounded border border-outline-variant/30 text-xs text-on-surface-variant leading-relaxed">
              <strong>Mathematical Verification:</strong> The quadratic distribution prevents single-issue factions from dominating council outcomes while fairly incentivizing substantiated claims over procedural filibustering.
            </div>
          </div>
        </div>
      </div>
    );
  }

  return null;
};
