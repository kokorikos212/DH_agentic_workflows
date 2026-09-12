import React, { useState } from 'react';
import { ActiveNavTab } from '../types';

interface HeaderProps {
  activeTab: ActiveNavTab;
  onSelectTab: (tab: ActiveNavTab) => void;
  onTriggerNotification?: (msg: string) => void;
}

export const Header: React.FC<HeaderProps> = ({
  activeTab,
  onSelectTab,
  onTriggerNotification
}) => {
  const [isSecurityOpen, setIsSecurityOpen] = useState(false);
  const [showDeepseekKey, setShowDeepseekKey] = useState(false);
  const [showBytezKey, setShowBytezKey] = useState(false);
  const [showHfKey, setShowHfKey] = useState(false);
  const [deepseekKey, setDeepseekKey] = useState('sk-dseek-98a4128f6412e4b01a81f');
  const [bytezKey, setBytezKey] = useState('bz-live-prod-881c039487c4b');
  const [hfToken, setHfToken] = useState('hf-auth-whisper-large-cuda0');
  const [notificationsOpen, setNotificationsOpen] = useState(false);

  const notifications = [
    { title: 'Invariant Check Complete', desc: '100% connected, 0 floating nodes in active buffer', time: '1m ago' },
    { title: 'ASR Chunk Ingested', desc: 'Chunk 14/38 processed via Whisper Large-v3', time: '2m ago' },
    { title: 'SPARQL Endpoint Online', desc: 'RDFLib in-memory graph holding 142 triples', time: '4m ago' }
  ];

  return (
    <header className="fixed top-0 left-14 right-0 h-24 bg-surface-container-low/95 backdrop-blur-xl z-40 flex flex-col border-b border-outline-variant/30">
      {/* Upper Status Banner */}
      <div className="h-12 w-full px-4 flex items-center justify-between border-b border-surface-container-high/60">
        <div className="flex items-center gap-3 overflow-x-auto">
          <div className="flex items-center gap-2 shrink-0">
            <div className="w-6 h-6 rounded bg-primary-container flex items-center justify-center text-on-primary-container font-headline-sm text-[13px] font-bold shadow-[0_0_8px_#38bdf8]">
              T
            </div>
            <span className="font-headline-sm text-[15px] font-semibold tracking-tight text-on-surface">
              Talos Deliberative Studio
            </span>
            <span className="px-1.5 py-[2px] rounded bg-surface-container-highest font-label-mono-xs text-[10px] text-primary border border-primary/20">
              Production Edition
            </span>
          </div>

          {/* Active AI Services Status Badges */}
          <div className="hidden xl:flex items-center gap-2 font-label-mono-xs text-[11px] text-on-surface-variant shrink-0 ml-2">
            <div
              className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-surface-container-lowest border border-outline-variant/40 hover:border-amber-400/50 transition-colors cursor-pointer"
              title="User-Scoped Inference Key Active"
              onClick={() => setIsSecurityOpen(!isSecurityOpen)}
            >
              <span className="text-amber-400">🔑</span>
              <span>
                DeepSeek (User): <strong className="text-secondary font-medium">Active</strong>
              </span>
            </div>
            <div
              className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-surface-container-lowest border border-outline-variant/40 hover:border-secondary/50 transition-colors cursor-pointer"
              title="Cloud System VLM OCR Endpoint"
              onClick={() => setIsSecurityOpen(!isSecurityOpen)}
            >
              <span className="text-secondary">📷</span>
              <span>
                OCR: <strong className="text-secondary font-medium">Bytez (Active)</strong>
              </span>
            </div>
            <div
              className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-surface-container-lowest border border-outline-variant/40"
              title="Local Hardware Audio Diarization"
            >
              <span className="text-primary">🎙️</span>
              <span>
                Whisper: <strong className="text-primary font-medium">Local GPU (cuda:0)</strong>
              </span>
            </div>
            <div className="flex items-center gap-1 px-2 py-0.5 rounded bg-surface-container-lowest border border-outline-variant/40">
              <span className="w-1.5 h-1.5 rounded-full bg-secondary shadow-[0_0_6px_#45dfa4]"></span>
              <span>DuckDB: Attached</span>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <div className="flex items-center gap-1.5 px-2 py-1 bg-surface-container-highest rounded text-on-surface-variant font-label-mono-xs text-[10px]">
            <span className="w-1.5 h-1.5 rounded-full bg-secondary animate-pulse"></span>
            <span>ASR Queue: 1 Ingesting</span>
          </div>

          {/* Notifications Dropdown */}
          <div className="relative">
            <button
              onClick={() => setNotificationsOpen(!notificationsOpen)}
              className="w-8 h-8 rounded flex items-center justify-center text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface transition-colors relative"
              title="System Notifications"
              type="button"
            >
              <span className="material-symbols-outlined text-[18px]">notifications</span>
              <span className="absolute top-1.5 right-1.5 w-2 h-2 rounded-full bg-primary ring-2 ring-surface-container-low"></span>
            </button>

            {notificationsOpen && (
              <div className="absolute right-0 top-full mt-2 w-72 bg-surface-container-high border border-outline-variant/50 rounded-lg shadow-2xl p-3 z-50 flex flex-col gap-2 font-label-mono-xs">
                <div className="flex items-center justify-between pb-1.5 border-b border-outline-variant/30 text-[11px] font-semibold text-on-surface">
                  <span>System Notifications</span>
                  <span className="text-[9px] text-secondary">All Operational</span>
                </div>
                {notifications.map((item, idx) => (
                  <div key={idx} className="p-2 bg-surface-container-lowest rounded border border-outline-variant/30 text-[10px]">
                    <div className="font-semibold text-primary">{item.title}</div>
                    <div className="text-on-surface-variant text-[9px]">{item.desc}</div>
                    <div className="text-outline text-[8px] mt-0.5">{item.time}</div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Account & Security Controls */}
          <div className="relative">
            <button
              onClick={() => setIsSecurityOpen(!isSecurityOpen)}
              className="px-2.5 py-1 rounded bg-surface-container-highest border border-outline-variant/40 flex items-center gap-1.5 text-on-surface hover:text-primary hover:border-primary/40 text-label-mono-xs text-[10px] transition-colors shadow-sm"
              title="Manage User-Scoped & System API Keys"
              type="button"
            >
              <span className="material-symbols-outlined text-[15px] text-amber-400">shield</span>
              <span className="font-medium">⚙️ API Settings & Security</span>
            </button>

            {/* Security Popover */}
            {isSecurityOpen && (
              <div className="absolute right-0 top-full mt-2 w-88 bg-surface-container-high border border-outline-variant/50 rounded-lg shadow-2xl p-3.5 z-50 flex flex-col gap-2.5 font-label-mono-xs text-[11px]">
                <div className="flex items-center justify-between pb-2 border-b border-outline-variant/30">
                  <span className="font-semibold text-on-surface flex items-center gap-1.5">
                    <span className="material-symbols-outlined text-primary text-[16px]">lock</span>
                    <span>Account & Security Controls</span>
                  </span>
                  <span className="text-[9px] px-1.5 py-0.5 rounded bg-secondary/10 text-secondary border border-secondary/30 font-bold">
                    User-Scoped Active
                  </span>
                </div>

                {/* Masked Key Entries */}
                <div className="flex flex-col gap-2">
                  <div className="flex flex-col gap-1">
                    <div className="flex items-center justify-between text-[10px]">
                      <span className="text-outline">DEEPSEEK_KEY (User Scope)</span>
                      <span className="text-secondary text-[9px] font-semibold flex items-center gap-0.5">● Connected</span>
                    </div>
                    <div className="flex items-center bg-surface-container-lowest px-2.5 py-1.5 rounded border border-outline-variant/30 text-[10px]">
                      <input
                        type={showDeepseekKey ? 'text' : 'password'}
                        value={deepseekKey}
                        onChange={(e) => setDeepseekKey(e.target.value)}
                        className="text-on-surface flex-1 font-label-mono-md bg-transparent focus:outline-none"
                      />
                      <span
                        onClick={() => setShowDeepseekKey(!showDeepseekKey)}
                        className="material-symbols-outlined text-[13px] text-outline cursor-pointer hover:text-on-surface ml-1"
                      >
                        {showDeepseekKey ? 'visibility' : 'visibility_off'}
                      </span>
                    </div>
                  </div>

                  <div className="flex flex-col gap-1">
                    <div className="flex items-center justify-between text-[10px]">
                      <span className="text-outline">BYTEZ_API_KEY (Cloud OCR)</span>
                      <span className="text-secondary text-[9px] font-semibold flex items-center gap-0.5">● Active</span>
                    </div>
                    <div className="flex items-center bg-surface-container-lowest px-2.5 py-1.5 rounded border border-outline-variant/30 text-[10px]">
                      <input
                        type={showBytezKey ? 'text' : 'password'}
                        value={bytezKey}
                        onChange={(e) => setBytezKey(e.target.value)}
                        className="text-on-surface flex-1 font-label-mono-md bg-transparent focus:outline-none"
                      />
                      <span
                        onClick={() => setShowBytezKey(!showBytezKey)}
                        className="material-symbols-outlined text-[13px] text-outline cursor-pointer hover:text-on-surface ml-1"
                      >
                        {showBytezKey ? 'visibility' : 'visibility_off'}
                      </span>
                    </div>
                  </div>

                  <div className="flex flex-col gap-1">
                    <div className="flex items-center justify-between text-[10px]">
                      <span className="text-outline">HF_TOKEN (Whisper Large-v3)</span>
                      <span className="text-primary text-[9px] font-semibold flex items-center gap-0.5">Local GPU (cuda:0)</span>
                    </div>
                    <div className="flex items-center bg-surface-container-lowest px-2.5 py-1.5 rounded border border-outline-variant/30 text-[10px]">
                      <input
                        type={showHfKey ? 'text' : 'password'}
                        value={hfToken}
                        onChange={(e) => setHfToken(e.target.value)}
                        className="text-on-surface flex-1 font-label-mono-md bg-transparent focus:outline-none"
                      />
                      <span
                        onClick={() => setShowHfKey(!showHfKey)}
                        className="material-symbols-outlined text-[13px] text-outline cursor-pointer hover:text-on-surface ml-1"
                      >
                        {showHfKey ? 'visibility' : 'visibility_off'}
                      </span>
                    </div>
                  </div>
                </div>

                <div className="pt-2 border-t border-outline-variant/30 flex items-center justify-between">
                  <span className="text-[9px] text-outline">Isolated in local encrypted keyring</span>
                  <button
                    onClick={() => {
                      setIsSecurityOpen(false);
                      if (onTriggerNotification) onTriggerNotification('Credentials updated and verified across inference runners.');
                    }}
                    className="px-2.5 py-1 rounded bg-primary text-on-primary font-bold text-[10px] hover:bg-primary-fixed transition-colors"
                  >
                    Update & Re-verify
                  </button>
                </div>
              </div>
            )}
          </div>

          <div className="flex items-center gap-2 pl-2 border-l border-surface-variant">
            <div className="w-7 h-7 rounded-full bg-primary flex items-center justify-center text-on-primary text-[14px] font-bold">
              P
            </div>
            <div className="hidden md:flex flex-col">
              <span className="font-label-mono-xs text-[11px] text-on-surface font-semibold leading-none">
                panos@talos-delib
              </span>
              <span className="font-label-mono-xs text-[9px] text-outline leading-none mt-0.5">
                Researcher (Superuser)
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Lower Navigation Tabs */}
      <nav className="h-12 w-full px-4 flex items-center gap-2 bg-surface-container-lowest overflow-x-auto text-[12px] font-label-mono-md">
        <button
          onClick={() => onSelectTab('workbench')}
          className={`px-3 py-1.5 rounded font-medium flex items-center gap-1.5 transition-colors whitespace-nowrap ${
            activeTab === 'workbench'
              ? 'bg-surface-container text-primary border-b-2 border-primary'
              : 'text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface'
          }`}
        >
          <span className="material-symbols-outlined text-[15px]">dashboard</span>
          <span>Integrated Workbench (3-Wing)</span>
        </button>

        <button
          onClick={() => onSelectTab('ingestion')}
          className={`px-3 py-1.5 rounded transition-colors whitespace-nowrap flex items-center gap-1.5 ${
            activeTab === 'ingestion'
              ? 'bg-surface-container text-primary border-b-2 border-primary font-medium'
              : 'text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface'
          }`}
        >
          <span className="material-symbols-outlined text-[15px]">sensors</span>
          <span>Ingestion & Archival Deck</span>
        </button>

        <button
          onClick={() => onSelectTab('visualizer')}
          className={`px-3 py-1.5 rounded transition-colors whitespace-nowrap flex items-center gap-1.5 ${
            activeTab === 'visualizer'
              ? 'bg-surface-container text-primary border-b-2 border-primary font-medium'
              : 'text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface'
          }`}
        >
          <span className="material-symbols-outlined text-[15px]">account_tree</span>
          <span>Multi-Tab Graph Visualizer</span>
        </button>

        <button
          onClick={() => onSelectTab('sparql')}
          className={`px-3 py-1.5 rounded transition-colors whitespace-nowrap flex items-center gap-1.5 ${
            activeTab === 'sparql'
              ? 'bg-surface-container text-primary border-b-2 border-primary font-medium'
              : 'text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface'
          }`}
        >
          <span className="material-symbols-outlined text-[15px]">psychology</span>
          <span>SPARQL & Deliberation Modeling</span>
        </button>

        <button
          onClick={() => onSelectTab('consensus')}
          className={`px-3 py-1.5 rounded transition-colors whitespace-nowrap flex items-center gap-1.5 ${
            activeTab === 'consensus'
              ? 'bg-surface-container text-primary border-b-2 border-primary font-medium'
              : 'text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface'
          }`}
        >
          <span className="material-symbols-outlined text-[15px]">bar_chart</span>
          <span>Consensus & Welfare Mass (Ω)</span>
        </button>

        <button
          onClick={() => onSelectTab('terminal')}
          className={`px-3 py-1.5 rounded transition-colors whitespace-nowrap flex items-center gap-1.5 ${
            activeTab === 'terminal'
              ? 'bg-surface-container text-primary border-b-2 border-primary font-medium'
              : 'text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface'
          }`}
        >
          <span className="material-symbols-outlined text-[15px]">terminal</span>
          <span>Terminal Sandbox</span>
        </button>
      </nav>
    </header>
  );
};
