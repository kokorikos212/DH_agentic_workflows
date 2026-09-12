import React, { useState } from 'react';
import { SPARQL_PRESETS, WELFARE_SPEAKERS, DIVERGENCE_TERMS, RAW_TURTLE_SAMPLE } from '../data/initialData';

interface Wing3DeliberationModelingProps {
  onTriggerNotification: (msg: string) => void;
  isCollapsed?: boolean;
  onToggleCollapse?: () => void;
}

export const Wing3DeliberationModeling: React.FC<Wing3DeliberationModelingProps> = ({
  onTriggerNotification,
  isCollapsed,
  onToggleCollapse
}) => {
  const [activeSubTab, setActiveSubTab] = useState<'sparql' | 'habermas' | 'consensus' | 'divergence'>('sparql');
  const [selectedPresetId, setSelectedPresetId] = useState('preset-1');
  const [customQuery, setCustomQuery] = useState(SPARQL_PRESETS[0].query);
  const [queryExecutionTime, setQueryExecutionTime] = useState<number>(4);
  const [isExecuting, setIsExecuting] = useState(false);
  const [displayedResults, setDisplayedResults] = useState(SPARQL_PRESETS[0]);
  const [divergenceMode, setDivergenceMode] = useState<'single' | 'comparative'>('single');

  const handleSelectPreset = (presetId: string) => {
    setSelectedPresetId(presetId);
    const found = SPARQL_PRESETS.find((p) => p.id === presetId);
    if (found) {
      setCustomQuery(found.query);
      setDisplayedResults(found);
      onTriggerNotification(`Staged preset: ${found.title}`);
    }
  };

  const handleExecuteSparql = () => {
    setIsExecuting(true);
    const execTime = Math.floor(Math.random() * 6) + 3;
    setTimeout(() => {
      setQueryExecutionTime(execTime);
      const current = SPARQL_PRESETS.find((p) => p.id === selectedPresetId) || SPARQL_PRESETS[0];
      setDisplayedResults(current);
      setIsExecuting(false);
      onTriggerNotification(`SPARQL query evaluated across 142 triples in ${execTime}ms. Matches: ${current.rows.length}`);
    }, 350);
  };

  const stageDiagnostic = (presetIndex: number, metricName: string) => {
    const preset = SPARQL_PRESETS[presetIndex];
    if (preset) {
      setSelectedPresetId(preset.id);
      setCustomQuery(preset.query);
      setDisplayedResults(preset);
      setActiveSubTab('sparql');
      onTriggerNotification(`Auto-staged SPARQL query for metric: ${metricName}`);
    }
  };

  const exportTtl = () => {
    const blob = new Blob([RAW_TURTLE_SAMPLE], { type: 'text/turtle' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'graph.ttl';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    onTriggerNotification('Downloaded graph.ttl W3C Turtle specification.');
  };

  const exportObsidian = () => {
    const md = `# Run #104 [Budget Debate 2026]
#ibis/Issue
[[Surplus Allocation 2026]]
- Responded by: [[Prioritize Computing Labs]], [[Subsidize Student Housing]]
- Rebuttal: [[Subsidize Student Housing]] rebuts [[Prioritize Computing Labs]] (weight: 0.85)
- Grounding: AIF verified, Invariant I-IV 100% pass.
`;
    const blob = new Blob([md], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'Deliberation_Run104.md';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    onTriggerNotification('Exported to Obsidian .md vault notes.');
  };

  const exportParquet = () => {
    onTriggerNotification('Serialized 142 triples to columnar Apache Parquet format (arrow-dataset-run104.parquet).');
  };

  if (isCollapsed) {
    return (
      <div className="bg-surface-container-low rounded-lg p-2 shadow-md border border-outline-variant/30 flex flex-col items-center gap-2">
        <button
          onClick={onToggleCollapse}
          className="w-8 h-8 rounded bg-surface-container hover:bg-surface-bright text-tertiary flex items-center justify-center transition-colors"
          title="Expand Wing 3"
        >
          <span className="material-symbols-outlined text-[18px]">first_page</span>
        </button>
        <span className="font-label-mono-xs text-[10px] text-outline vertical-text py-2" style={{ writingMode: 'vertical-rl' }}>
          Wing 3: Deliberation Modeling
        </span>
      </div>
    );
  }

  return (
    <section className="flex flex-col gap-3">
      <div className="bg-surface-container-low rounded-lg p-3 shadow-md border border-outline-variant/30 flex flex-col gap-2.5">
        {/* Wing 3 Header */}
        <div className="flex items-center justify-between border-b border-surface-container-high pb-2">
          <div className="flex items-center gap-1.5">
            <span className="material-symbols-outlined text-tertiary text-[18px]">psychology</span>
            <span className="font-headline-sm text-[15px] font-semibold text-on-surface">
              Wing 3: Deliberation Modeling
            </span>
          </div>
          {onToggleCollapse && (
            <button
              onClick={onToggleCollapse}
              className="w-6 h-6 rounded bg-surface-container hover:bg-surface-bright text-on-surface-variant flex items-center justify-center transition-colors"
              title="Collapse Wing 3"
              type="button"
            >
              <span className="material-symbols-outlined text-[15px]">last_page</span>
            </button>
          )}
        </div>

        {/* Sub-Tabs: SPARQL, Habermas, Consensus, Divergence */}
        <div className="flex items-center gap-1 bg-surface-container-lowest p-1 rounded overflow-x-auto">
          <button
            onClick={() => setActiveSubTab('sparql')}
            className={`px-2 py-1 rounded font-label-mono-xs text-[11px] font-medium shrink-0 transition-colors ${
              activeSubTab === 'sparql'
                ? 'bg-surface-container text-primary border-b border-primary'
                : 'text-on-surface-variant hover:bg-surface-container-high'
            }`}
          >
            SPARQL
          </button>
          <button
            onClick={() => setActiveSubTab('habermas')}
            className={`px-2 py-1 rounded font-label-mono-xs text-[11px] shrink-0 transition-colors ${
              activeSubTab === 'habermas'
                ? 'bg-surface-container text-secondary border-b border-secondary font-medium'
                : 'text-on-surface-variant hover:bg-surface-container-high'
            }`}
          >
            Habermas Metrics
          </button>
          <button
            onClick={() => setActiveSubTab('consensus')}
            className={`px-2 py-1 rounded font-label-mono-xs text-[11px] shrink-0 transition-colors ${
              activeSubTab === 'consensus'
                ? 'bg-surface-container text-amber-300 border-b border-amber-300 font-medium'
                : 'text-on-surface-variant hover:bg-surface-container-high'
            }`}
          >
            Consensus (Ω)
          </button>
          <button
            onClick={() => setActiveSubTab('divergence')}
            className={`px-2 py-1 rounded font-label-mono-xs text-[11px] shrink-0 transition-colors ${
              activeSubTab === 'divergence'
                ? 'bg-surface-container text-tertiary border-b border-tertiary font-medium'
                : 'text-on-surface-variant hover:bg-surface-container-high'
            }`}
          >
            Divergence
          </button>
        </div>

        {/* Auto-Staging SPARQL Diagnostic Cards */}
        <div className="grid grid-cols-2 gap-1.5">
          <div
            onClick={() => stageDiagnostic(0, 'Connectivity Ratio')}
            className="bg-surface-container-lowest p-2 rounded border border-outline-variant/30 flex flex-col gap-0.5 hover:border-primary/50 cursor-pointer transition-colors group"
            title="Click to Stage SPARQL Query (Auto-Staged, Click Run to Execute)"
          >
            <div className="flex items-center justify-between text-[9px] font-label-mono-xs">
              <span className="text-outline">Connectivity Ratio</span>
              <span className="text-secondary font-bold">0.94 Robust</span>
            </div>
            <div className="text-[9px] font-label-mono-xs text-primary group-hover:underline">
              Click to Stage SPARQL Query
            </div>
          </div>

          <div
            onClick={() => stageDiagnostic(2, 'Procedural Equality')}
            className="bg-surface-container-lowest p-2 rounded border border-outline-variant/30 flex flex-col gap-0.5 hover:border-primary/50 cursor-pointer transition-colors group"
            title="Click to Stage SPARQL Query (Auto-Staged, Click Run to Execute)"
          >
            <div className="flex items-center justify-between text-[9px] font-label-mono-xs">
              <span className="text-outline">Procedural Equality</span>
              <span className="text-secondary font-bold">0.88 Symmetric</span>
            </div>
            <div className="text-[9px] font-label-mono-xs text-primary group-hover:underline">
              Click to Stage SPARQL Query
            </div>
          </div>

          <div
            onClick={() => stageDiagnostic(0, 'Claim Justification')}
            className="bg-surface-container-lowest p-2 rounded border border-outline-variant/30 flex flex-col gap-0.5 hover:border-primary/50 cursor-pointer transition-colors group"
            title="Click to Stage SPARQL Query (Auto-Staged, Click Run to Execute)"
          >
            <div className="flex items-center justify-between text-[9px] font-label-mono-xs">
              <span className="text-outline">Claim Justification</span>
              <span className="text-secondary font-bold">Jc = 0.76</span>
            </div>
            <div className="text-[9px] font-label-mono-xs text-primary group-hover:underline">
              Click to Stage SPARQL Query
            </div>
          </div>

          <div
            onClick={() => stageDiagnostic(1, 'Siloing & Frag.')}
            className="bg-surface-container-lowest p-2 rounded border border-outline-variant/30 flex flex-col gap-0.5 hover:border-primary/50 cursor-pointer transition-colors group"
            title="Click to Stage SPARQL Query (Auto-Staged, Click Run to Execute)"
          >
            <div className="flex items-center justify-between text-[9px] font-label-mono-xs">
              <span className="text-outline">Siloing & Frag.</span>
              <span className="text-secondary font-bold">0.12 Low Echo</span>
            </div>
            <div className="text-[9px] font-label-mono-xs text-primary group-hover:underline">
              Click to Stage SPARQL Query
            </div>
          </div>
        </div>

        {/* 3A: Case-Aware SPARQL Runner */}
        <div className="flex flex-col gap-2">
          <div className="flex flex-col gap-1">
            <div className="flex items-center justify-between">
              <label className="font-label-mono-xs text-[9px] text-outline uppercase tracking-wider">
                Semantic Query Presets (IBIS / AIF / PROV)
              </label>
              <span className="px-1.5 py-0.2 rounded bg-surface-container text-amber-300 font-label-mono-xs text-[9px] border border-amber-300/30">
                Auto-Staged (Click Run to Execute)
              </span>
            </div>
            <select
              value={selectedPresetId}
              onChange={(e) => handleSelectPreset(e.target.value)}
              className="w-full bg-surface-container-lowest text-on-surface font-label-mono-xs text-[11px] px-2 py-1.5 rounded border border-outline-variant/30 focus:outline-none cursor-pointer"
            >
              {SPARQL_PRESETS.map((preset) => (
                <option key={preset.id} value={preset.id}>
                  {preset.title}
                </option>
              ))}
            </select>
          </div>

          {/* CodeMirror-Style SPARQL Editor */}
          <div className="bg-surface-container-lowest rounded p-2 flex flex-col gap-1 border border-outline-variant/30 shadow-inner">
            <div className="flex items-center justify-between text-[9px] font-label-mono-xs text-outline pb-1 border-b border-surface-container">
              <span>SPARQL 1.1 Endpoint (RDFLib In-Memory Graph)</span>
              <span className="text-secondary font-bold">142 triples</span>
            </div>

            <textarea
              value={customQuery}
              onChange={(e) => setCustomQuery(e.target.value)}
              rows={8}
              className="w-full bg-transparent font-label-mono-xs text-[10px] text-on-surface-variant focus:outline-none resize-none leading-tight py-1 selection:bg-primary selection:text-on-primary"
              spellCheck={false}
            />
          </div>

          <button
            onClick={handleExecuteSparql}
            disabled={isExecuting}
            className="w-full bg-secondary-container hover:bg-secondary text-on-secondary font-label-mono-xs text-[11px] font-semibold py-1.5 rounded flex items-center justify-center gap-1 shadow transition-all active:scale-[0.99] disabled:opacity-50"
            type="button"
          >
            <span className="material-symbols-outlined text-[15px]">play_arrow</span>
            <span>{isExecuting ? 'Executing in RDFLib...' : 'Execute SPARQL Query'}</span>
          </button>

          {/* Query Results Preview Table */}
          <div className="bg-surface-container-lowest rounded p-1.5 flex flex-col gap-1 border border-outline-variant/30">
            <div className="flex items-center justify-between text-[9px] font-label-mono-xs text-outline">
              <span className="uppercase tracking-wider">
                Results Dataframe ({displayedResults.rows.length} matches)
              </span>
              <span className="text-secondary">Execution: {queryExecutionTime}ms</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full font-label-mono-xs text-[10px] text-left text-on-surface-variant">
                <thead>
                  <tr className="text-outline border-b border-surface-container">
                    {displayedResults.columns.map((col, idx) => (
                      <th key={idx} className="py-1 px-1.5 font-medium">
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {displayedResults.rows.map((row, rIdx) => (
                    <tr key={rIdx} className="hover:bg-surface-container border-b border-surface-container/30 last:border-0">
                      {displayedResults.columns.map((col, cIdx) => {
                        const val = String(row[col] ?? '');
                        let color = 'text-on-surface-variant';
                        if (cIdx === 0) color = 'text-primary font-medium';
                        else if (cIdx === 1) color = 'text-secondary truncate max-w-[110px]';
                        else if (val === '1') color = 'text-error font-bold';
                        else if (val === '0') color = 'text-outline';

                        return (
                          <td key={cIdx} className={`py-1 px-1.5 ${color}`}>
                            {val}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* 3B: Damped Consensus Currency & Deliberative Welfare Mass */}
        <div className="border-t border-surface-container-high pt-2 flex flex-col gap-2">
          <div className="flex items-center justify-between font-label-mono-xs text-[11px]">
            <span className="font-semibold text-amber-300 flex items-center gap-1">
              <span className="material-symbols-outlined text-[15px]">toll</span>
              <span>Damped Deliberative Welfare Mass (Ω) & Currency</span>
            </span>
            <span className="text-secondary bg-surface-container-lowest px-1.5 py-0.5 rounded text-[9px] font-bold">
              Anti-Arbitrage
            </span>
          </div>

          {/* Formula card */}
          <div className="bg-surface-container-lowest p-2 rounded border border-amber-400/30 flex flex-col gap-1 font-label-mono-xs text-[10px]">
            <div className="flex items-center justify-between">
              <span className="text-on-surface font-semibold">Deliberative Welfare Mass (Damped):</span>
              <span className="text-amber-300 font-bold">Ω = ∑ w(e) = 246.4</span>
            </div>
            <div className="text-[9px] text-outline">
              w_cycle penalty: 0.85 · w_evidence bonus: 1.25 (prevents spam cycles)
            </div>
            <div className="flex items-center justify-between pt-1 border-t border-surface-container text-[9px]">
              <span className="text-outline">Minted Consensus Tokens:</span>
              <span className="text-primary font-bold">S = κ · Ω = 123.2 QTV</span>
            </div>
          </div>

          {/* Expandable Dividend Table */}
          <div className="bg-surface-container-lowest rounded p-1.5 flex flex-col gap-1 border border-outline-variant/30">
            <div className="flex items-center justify-between text-[9px] font-label-mono-xs text-outline">
              <span className="uppercase tracking-wider">Dividend Distribution & QV Weights</span>
              <span className="text-primary font-mono">v_i = √S_i</span>
            </div>
            <table className="w-full font-label-mono-xs text-[10px] text-left text-on-surface-variant">
              <thead>
                <tr className="text-outline border-b border-surface-container text-[9px]">
                  <th className="py-1 px-1">Speaker</th>
                  <th className="py-1 px-1 text-center">Marginal (M_i)</th>
                  <th className="py-1 px-1 text-center">Tokens (S_i)</th>
                  <th className="py-1 px-1 text-right">Weight (v_i)</th>
                </tr>
              </thead>
              <tbody>
                {WELFARE_SPEAKERS.map((s, idx) => (
                  <tr key={idx} className="hover:bg-surface-container">
                    <td className="py-1 px-1 text-primary font-medium">{s.speaker}</td>
                    <td className="py-1 px-1 text-center text-outline">{s.marginal}</td>
                    <td className="py-1 px-1 text-center text-amber-300 font-medium">{s.tokens}</td>
                    <td className="py-1 px-1 text-right text-secondary font-bold">{s.weight}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* 3C: Dual-Corpus Vocabulary Divergence (Monroe Log-Odds) */}
        <div className="border-t border-surface-container-high pt-2 flex flex-col gap-2">
          <div className="flex items-center justify-between text-[10px] font-label-mono-xs">
            <span className="text-on-surface font-semibold">Vocabulary Divergence (Monroe Log-Odds)</span>
            <div className="flex gap-1 text-[9px]">
              <button
                onClick={() => setDivergenceMode('single')}
                className={`px-2 py-0.5 rounded font-bold transition-colors ${
                  divergenceMode === 'single'
                    ? 'bg-surface-container text-primary border border-primary/20'
                    : 'bg-surface-container-lowest text-outline hover:text-on-surface'
                }`}
              >
                Single Text Analysis
              </button>
              <button
                onClick={() => setDivergenceMode('comparative')}
                className={`px-2 py-0.5 rounded transition-colors ${
                  divergenceMode === 'comparative'
                    ? 'bg-surface-container text-primary border border-primary/20 font-bold'
                    : 'bg-surface-container-lowest text-outline hover:text-on-surface border border-outline-variant/30'
                }`}
              >
                Comparative Divergence
              </button>
            </div>
          </div>

          <div className="bg-surface-container-lowest p-2 rounded border border-outline-variant/30 flex flex-col gap-1.5 font-label-mono-xs text-[10px]">
            <div className="flex items-center justify-between text-[9px] pb-1 border-b border-surface-container">
              <span className="text-outline">Corpus A vs Corpus B</span>
              <span className="text-secondary font-medium">JSD: 0.34 · χ²: 84.2 (p &lt; 0.001) · CosSim: 0.72</span>
            </div>

            {DIVERGENCE_TERMS.map((t, idx) => (
              <div
                key={idx}
                className="flex items-center justify-between py-0.5 border-b border-surface-container/60 last:border-0"
              >
                <span className={`${t.color} font-medium`}>{t.term}</span>
                <span className="text-outline">
                  z = <strong className={t.color}>{t.zScore > 0 ? `+${t.zScore}` : t.zScore}</strong> ({t.faction})
                </span>
              </div>
            ))}
          </div>

          {/* Export Bridges Dock */}
          <div className="grid grid-cols-3 gap-1.5 pt-1">
            <button
              onClick={exportTtl}
              className="bg-surface-container hover:bg-surface-bright text-primary font-label-mono-xs text-[10px] py-1.5 rounded flex items-center justify-center gap-1 border border-primary/20 transition-colors"
              type="button"
            >
              <span className="material-symbols-outlined text-[13px]">download</span>
              <span>.ttl RDF</span>
            </button>
            <button
              onClick={exportObsidian}
              className="bg-surface-container hover:bg-surface-bright text-tertiary font-label-mono-xs text-[10px] py-1.5 rounded flex items-center justify-center gap-1 border border-tertiary/20 transition-colors"
              type="button"
            >
              <span className="material-symbols-outlined text-[13px]">description</span>
              <span>Obsidian .md</span>
            </button>
            <button
              onClick={exportParquet}
              className="bg-surface-container hover:bg-surface-bright text-secondary font-label-mono-xs text-[10px] py-1.5 rounded flex items-center justify-center gap-1 border border-secondary/20 transition-colors"
              type="button"
            >
              <span className="material-symbols-outlined text-[13px]">table_chart</span>
              <span>Parquet</span>
            </button>
          </div>
        </div>
      </div>
    </section>
  );
};
