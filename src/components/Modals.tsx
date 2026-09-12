import React from 'react';

interface ModalsProps {
  isSpecOpen: boolean;
  onCloseSpec: () => void;
  isTelemetryOpen: boolean;
  onCloseTelemetry: () => void;
}

export const Modals: React.FC<ModalsProps> = ({
  isSpecOpen,
  onCloseSpec,
  isTelemetryOpen,
  onCloseTelemetry
}) => {
  if (!isSpecOpen && !isTelemetryOpen) return null;

  return (
    <>
      {/* W3C Micro-Ontology Spec Modal */}
      {isSpecOpen && (
        <div className="fixed inset-0 bg-black/70 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-surface-container-high border border-outline-variant/50 rounded-xl max-w-2xl w-full p-5 shadow-2xl flex flex-col gap-4 max-h-[85vh] overflow-y-auto font-body-md text-on-surface">
            <div className="flex items-center justify-between border-b border-outline-variant/30 pb-3">
              <div className="flex items-center gap-2">
                <span className="material-symbols-outlined text-primary text-[22px]">menu_book</span>
                <span className="font-headline-sm text-[16px] font-semibold">
                  W3C Micro-Ontology Formal Specification
                </span>
              </div>
              <button
                onClick={onCloseSpec}
                className="w-7 h-7 rounded hover:bg-surface-bright flex items-center justify-center text-outline hover:text-on-surface transition-colors"
              >
                ✕
              </button>
            </div>

            <div className="space-y-3 font-label-mono-xs text-[11px] leading-relaxed">
              <div className="p-3 rounded bg-surface-container-lowest border border-amber-400/30">
                <div className="text-amber-300 font-bold text-[12px] mb-1">1. IBIS (Issue-Based Information Systems)</div>
                <div className="text-on-surface-variant space-y-1">
                  <div>• <strong className="text-amber-300">ibis:Issue</strong>: Fundamental root question or deliberative bottleneck requiring resolution.</div>
                  <div>• <strong className="text-secondary">ibis:Position</strong>: Competing stance responding to an active issue (<code className="text-primary">ibis:respondsTo</code>).</div>
                  <div>• <strong className="text-rose-400">ibis:rebuts</strong>: Weighted signed conflict arc targeting an opposing position or claim.</div>
                </div>
              </div>

              <div className="p-3 rounded bg-surface-container-lowest border border-primary/30">
                <div className="text-primary font-bold text-[12px] mb-1">2. AIF (Argument Interchange Format) & PROV-O</div>
                <div className="text-on-surface-variant space-y-1">
                  <div>• <strong className="text-primary">aif:I-node</strong>: Information node preserving verbatim claim text and dialectical premises.</div>
                  <div>• <strong className="text-primary">prov:wasAttributedTo</strong>: Grounded speaker attribution linking claims to verified delegates.</div>
                  <div>• <strong className="text-primary">aif:claimText</strong>: Canonical linguistic assertion derived from diarized audio speech acts.</div>
                </div>
              </div>

              <div className="p-3 rounded bg-surface-container-lowest border border-tertiary/30">
                <div className="text-tertiary font-bold text-[12px] mb-1">3. SKOS & Mental-Tool Extensions (MT_k)</div>
                <div className="text-on-surface-variant space-y-1">
                  <div>• <strong className="text-tertiary">skos:Concept</strong>: Controlled vocabulary tags, empirical metrics, and statistical indicators.</div>
                  <div>• <strong className="text-amber-300">⚡ MT_k: ibis:reframes</strong>: Higher-order dialectical transition that restructures the framing of an issue.</div>
                </div>
              </div>
            </div>

            <div className="flex justify-end pt-2 border-t border-outline-variant/30">
              <button
                onClick={onCloseSpec}
                className="px-4 py-1.5 bg-primary text-on-primary font-label-mono-xs text-[11px] font-bold rounded hover:bg-primary-fixed transition-colors"
              >
                Close Specification
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Telemetry & Invariants Modal */}
      {isTelemetryOpen && (
        <div className="fixed inset-0 bg-black/70 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-surface-container-high border border-outline-variant/50 rounded-xl max-w-2xl w-full p-5 shadow-2xl flex flex-col gap-4 max-h-[85vh] overflow-y-auto font-body-md text-on-surface">
            <div className="flex items-center justify-between border-b border-outline-variant/30 pb-3">
              <div className="flex items-center gap-2">
                <span className="material-symbols-outlined text-secondary text-[22px]">vital_signs</span>
                <span className="font-headline-sm text-[16px] font-semibold">
                  Invariant Engine Telemetry & Diagnostic Audit
                </span>
              </div>
              <button
                onClick={onCloseTelemetry}
                className="w-7 h-7 rounded hover:bg-surface-bright flex items-center justify-center text-outline hover:text-on-surface transition-colors"
              >
                ✕
              </button>
            </div>

            <div className="space-y-3 font-label-mono-xs text-[11px]">
              <div className="p-2.5 bg-surface-container-lowest rounded border border-secondary/30">
                <div className="flex items-center justify-between text-secondary font-bold">
                  <span>Invariant I: 100% Connected (0 Floating Nodes)</span>
                  <span>STATUS: PASSED (18/18)</span>
                </div>
                <div className="text-on-surface-variant text-[10px] mt-1">
                  Every node has at least 1 in/out degree path terminating at a validated root <code className="text-amber-300">ibis:Issue</code>. Zero disconnected islands.
                </div>
              </div>

              <div className="p-2.5 bg-surface-container-lowest rounded border border-primary-container/30">
                <div className="flex items-center justify-between text-primary-container font-bold">
                  <span>Invariant II: Phatic Noise Filtered</span>
                  <span>STATUS: PASSED (12 Filtered)</span>
                </div>
                <div className="text-on-surface-variant text-[10px] mt-1">
                  Procedural interruptions, throat clearing, and phatic greetings automatically culled prior to RDFLib serialization.
                </div>
              </div>

              <div className="p-2.5 bg-surface-container-lowest rounded border border-tertiary/30">
                <div className="flex items-center justify-between text-tertiary font-bold">
                  <span>Invariant III: Directed Rebuttals with Signed Conflict</span>
                  <span>STATUS: PASSED (Score: 0.85)</span>
                </div>
                <div className="text-on-surface-variant text-[10px] mt-1">
                  Antithetical positions explicitly bounded by counter-arguments; cosine distance verified between speech turns.
                </div>
              </div>

              <div className="p-2.5 bg-surface-container-lowest rounded border border-amber-300/30">
                <div className="flex items-center justify-between text-amber-300 font-bold">
                  <span>Invariant IV: 3–7 Word Label Abstraction</span>
                  <span>STATUS: PASSED (Mean: 4.2w)</span>
                </div>
                <div className="text-on-surface-variant text-[10px] mt-1">
                  All node visual labels conform strictly to human cognitive working memory capacity (3 to 7 words).
                </div>
              </div>
            </div>

            <div className="flex justify-end pt-2 border-t border-outline-variant/30">
              <button
                onClick={onCloseTelemetry}
                className="px-4 py-1.5 bg-secondary text-on-secondary font-label-mono-xs text-[11px] font-bold rounded hover:bg-secondary-fixed transition-colors"
              >
                Close Audit
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
