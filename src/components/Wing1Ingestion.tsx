import React, { useState } from 'react';
import { BatchJob, TelemetryLog } from '../types';

interface Wing1IngestionProps {
  batchJobs: BatchJob[];
  telemetryLogs: TelemetryLog[];
  onTriggerNotification: (msg: string) => void;
  onAddLog: (log: Omit<TelemetryLog, 'id'>) => void;
  isCollapsed?: boolean;
  onToggleCollapse?: () => void;
}

export const Wing1Ingestion: React.FC<Wing1IngestionProps> = ({
  batchJobs,
  telemetryLogs,
  onTriggerNotification,
  onAddLog,
  isCollapsed,
  onToggleCollapse
}) => {
  const [activeTab, setActiveTab] = useState<'harvester' | 'ocr'>('harvester');
  const [videoUrl, setVideoUrl] = useState('https://youtu.be/gr-student-senate-2026-b');
  const [resumeChecked, setResumeChecked] = useState(true);
  const [mockChecked, setMockChecked] = useState(false);
  const [targetOutput, setTargetOutput] = useState('Original (No Translate)');
  const [isProcessing, setIsProcessing] = useState(false);
  const [ocrProcessing, setOcrProcessing] = useState(false);

  const handleTranscribe = () => {
    setIsProcessing(true);
    onTriggerNotification('Whisper ASR pipeline dispatched on local GPU (cuda:0)...');
    
    setTimeout(() => {
      onAddLog({
        timestamp: new Date().toTimeString().slice(0, 8),
        source: 'ASR RUNNER →',
        message: 'Diarized 24 new speech turns from 16kHz audio stream',
        colorClass: 'text-primary'
      });
    }, 600);

    setTimeout(() => {
      onAddLog({
        timestamp: new Date().toTimeString().slice(0, 8),
        source: 'INVARIANTS →',
        message: 'Bound new speech acts to <ex:Issue_Surplus_2026>',
        colorClass: 'text-secondary'
      });
      setIsProcessing(false);
      onTriggerNotification('Transcription completed & pushed to Discourse Buffer!');
    }, 1400);
  };

  const handleRunOcr = () => {
    setOcrProcessing(true);
    onTriggerNotification('VLM Document OCR dispatched via Bytez endpoint...');

    setTimeout(() => {
      onAddLog({
        timestamp: new Date().toTimeString().slice(0, 8),
        source: 'VLM OCR →',
        message: `Extracted table of accounts from Student_Budget_2026.pdf (${targetOutput})`,
        colorClass: 'text-tertiary'
      });
      setOcrProcessing(false);
      onTriggerNotification('VLM OCR finished: 18 financial triples emitted.');
    }, 1200);
  };

  const downloadBatchZip = (batchId: string) => {
    const jsonManifest = JSON.stringify({
      batchId,
      exportedAt: new Date().toISOString(),
      format: 'talos-batch-v2',
      speechActs: 38,
      audioEncoding: 'FLAC 16kHz mono',
      triplesRef: 'graph.ttl'
    }, null, 2);
    const blob = new Blob([jsonManifest], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${batchId}_manifest.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    onTriggerNotification(`Downloaded manifest & archive index for ${batchId}`);
  };

  if (isCollapsed) {
    return (
      <div className="bg-surface-container-low rounded-lg p-2 shadow-md border border-outline-variant/30 flex flex-col items-center gap-2">
        <button
          onClick={onToggleCollapse}
          className="w-8 h-8 rounded bg-surface-container hover:bg-surface-bright text-primary flex items-center justify-center transition-colors"
          title="Expand Wing 1"
        >
          <span className="material-symbols-outlined text-[18px]">last_page</span>
        </button>
        <span className="font-label-mono-xs text-[10px] text-outline vertical-text py-2" style={{ writingMode: 'vertical-rl' }}>
          Wing 1: Ingest & Archival
        </span>
      </div>
    );
  }

  return (
    <section className="flex flex-col gap-3">
      {/* Ingestion Hub Card */}
      <div className="bg-surface-container-low rounded-lg p-3 shadow-md border border-outline-variant/30 flex flex-col gap-3 relative">
        <div className="flex items-center justify-between border-b border-surface-container-high pb-2">
          <div className="flex items-center gap-1.5">
            <span className="material-symbols-outlined text-primary text-[18px]">input</span>
            <span className="font-headline-sm text-[15px] font-semibold text-on-surface">
              Wing 1: Ingest & Archival
            </span>
          </div>
          <div className="flex items-center gap-1">
            <span className="px-1.5 py-0.5 rounded bg-surface-container-highest text-primary font-label-mono-xs text-[10px]">
              Active
            </span>
            {onToggleCollapse && (
              <button
                onClick={onToggleCollapse}
                className="w-6 h-6 rounded bg-surface-container hover:bg-surface-bright text-on-surface-variant flex items-center justify-center transition-colors"
                title="Collapse Wing 1"
                type="button"
              >
                <span className="material-symbols-outlined text-[15px]">first_page</span>
              </button>
            )}
          </div>
        </div>

        {/* Sub-Tabs: Civic Harvester vs VLM Document OCR */}
        <div className="flex items-center gap-1 bg-surface-container-lowest p-1 rounded">
          <button
            onClick={() => setActiveTab('harvester')}
            className={`flex-1 px-2 py-1 rounded font-label-mono-xs text-[10px] shrink-0 flex items-center justify-center gap-1 transition-colors ${
              activeTab === 'harvester'
                ? 'bg-surface-container text-primary font-semibold border-b border-primary'
                : 'hover:bg-surface-container-high text-on-surface-variant'
            }`}
          >
            <span>🎥</span>
            <span className="truncate">Civic Harvester & ASR</span>
          </button>
          <button
            onClick={() => setActiveTab('ocr')}
            className={`flex-1 px-2 py-1 rounded font-label-mono-xs text-[10px] shrink-0 flex items-center justify-center gap-1 transition-colors ${
              activeTab === 'ocr'
                ? 'bg-surface-container text-secondary font-semibold border-b border-secondary'
                : 'hover:bg-surface-container-high text-on-surface-variant'
            }`}
          >
            <span>📷</span>
            <span className="truncate">VLM Document OCR</span>
          </button>
        </div>

        <div className="flex flex-col gap-2.5">
          {/* Spectrogram Graphic Card */}
          <div className="relative rounded overflow-hidden h-24 bg-surface-container-highest shadow-inner border border-outline-variant/30">
            <img
              className="w-full h-full object-cover opacity-60 mix-blend-luminosity"
              alt="Audio spectrogram showing voice activity detection for Greek and English student council plenary"
              src="https://lh3.googleusercontent.com/aida-public/AB6AXuDrvAkJ05c4vaHV3S88elbzkD08pLzUCQunUCioE9n8O_gATfh5IijdceyD3mQt7tkZhM1uFU8-P0TizHNGet8Cq-gay78M813PZ_huJX1JmhJhkp7hxIp2NNzvWyWtZfdbGEEaNthu3ss9JJTSEE3xaMUODvwBT8MaB1SkZhdmQr6nGQsOXTZeeK1KHm8BDTHo-BewnuPg-DXFrJVZgaY3pCir0pTSPEPEM2I3KRjbGQMehNacx2NhQQ"
            />
            <div className="absolute inset-0 bg-gradient-to-t from-surface-container-lowest via-surface-container-lowest/50 to-transparent flex items-end p-2 justify-between">
              <div className="flex items-center gap-1.5">
                <span className="material-symbols-outlined text-secondary text-[16px]">podium</span>
                <span className="font-label-mono-xs text-[11px] font-semibold text-on-surface">
                  Student Senate Plenary 2026
                </span>
              </div>
              <span className="font-label-mono-xs text-[9px] text-secondary bg-surface-container-lowest/80 px-1.5 py-0.5 rounded border border-secondary/30">
                16kHz Mono ASR
              </span>
            </div>
          </div>

          <div className="flex flex-col gap-1">
            <div className="flex items-center justify-between">
              <label className="font-label-mono-xs text-[11px] text-on-surface-variant font-medium">
                Civic Debate URL / Video ID
              </label>
              <span className="font-label-mono-xs text-[9px] text-outline">yt-dlp v2024.12</span>
            </div>
            <div className="flex items-center bg-surface-container-lowest rounded px-2 py-1.5 border border-outline-variant/40 focus-within:border-primary">
              <span className="material-symbols-outlined text-outline text-[16px] mr-1.5">link</span>
              <input
                className="bg-transparent font-label-mono-xs text-[11px] text-on-surface w-full focus:outline-none"
                type="text"
                value={videoUrl}
                onChange={(e) => setVideoUrl(e.target.value)}
              />
            </div>

            <div className="flex items-center justify-between mt-1">
              <div className="flex items-center gap-2 text-[9px] font-label-mono-xs text-outline">
                <label className="flex items-center gap-1 cursor-pointer">
                  <input
                    checked={resumeChecked}
                    onChange={(e) => setResumeChecked(e.target.checked)}
                    className="rounded bg-surface-container border-outline-variant/40 text-primary focus:ring-0 w-3 h-3"
                    type="checkbox"
                  />
                  <span>--resume</span>
                </label>
                <label className="flex items-center gap-1 cursor-pointer">
                  <input
                    checked={mockChecked}
                    onChange={(e) => setMockChecked(e.target.checked)}
                    className="rounded bg-surface-container border-outline-variant/40 text-primary focus:ring-0 w-3 h-3"
                    type="checkbox"
                  />
                  <span>--mock</span>
                </label>
              </div>
              <div className="flex gap-1">
                <button
                  onClick={() => setVideoUrl('https://youtu.be/gr-student-senate-2026-b')}
                  className="text-[9px] font-label-mono-xs px-1.5 py-0.5 rounded bg-surface-container text-primary hover:bg-surface-bright border border-primary/20"
                >
                  Council 2026
                </button>
                <button
                  onClick={() => setVideoUrl('https://parliament.gr/plenary/session-2026-09')}
                  className="text-[9px] font-label-mono-xs px-1.5 py-0.5 rounded bg-surface-container text-outline hover:bg-surface-bright border border-outline-variant/30"
                >
                  Hellenic
                </button>
              </div>
            </div>
          </div>

          {/* VLM Language & Scan Controls */}
          <div className="bg-surface-container-lowest p-2 rounded border border-outline-variant/30 flex flex-col gap-1.5 font-label-mono-xs text-[10px]">
            <div className="flex items-center justify-between text-outline">
              <span className="text-primary font-semibold flex items-center gap-1">
                <span className="material-symbols-outlined text-[13px] text-secondary">document_scanner</span>
                <span>VLM OCR Document Translation</span>
              </span>
              <span className="text-outline text-[9px]">Bytez / Qwen2.5</span>
            </div>
            <div className="flex items-center justify-between gap-1">
              <span className="text-outline text-[9px]">Target Output:</span>
              <select
                value={targetOutput}
                onChange={(e) => setTargetOutput(e.target.value)}
                className="bg-surface-container text-on-surface font-label-mono-xs text-[10px] px-1.5 py-0.5 rounded border border-outline-variant/30 focus:outline-none cursor-pointer"
              >
                <option>Original (No Translate)</option>
                <option>Translate to English</option>
                <option>Translate to Greek</option>
              </select>
            </div>
          </div>

          <div className="flex flex-col gap-1.5">
            <button
              onClick={handleTranscribe}
              disabled={isProcessing}
              className="w-full bg-primary hover:bg-primary-fixed text-on-primary font-label-mono-xs text-[11px] font-semibold py-2 rounded flex items-center justify-center gap-1.5 shadow transition-all active:scale-[0.99] disabled:opacity-50"
              type="button"
            >
              <span className="material-symbols-outlined text-[16px]">bolt</span>
              <span>{isProcessing ? 'Transcribing (Whisper GPU)...' : '⚡ Transcribe & Push to Discourse Buffer'}</span>
            </button>

            <button
              onClick={handleRunOcr}
              disabled={ocrProcessing}
              className="w-full bg-surface-container hover:bg-surface-bright text-secondary font-label-mono-xs text-[10px] font-semibold py-1.5 rounded flex items-center justify-center gap-1 border border-secondary/30 transition-all active:scale-[0.99] disabled:opacity-50"
              type="button"
            >
              <span className="material-symbols-outlined text-[14px]">document_scanner</span>
              <span>{ocrProcessing ? 'Running Bytez VLM...' : '⚡ Run VLM OCR & Push to Buffer'}</span>
            </button>
          </div>
        </div>
      </div>

      {/* Batch Job Queue & Manifest Inspector */}
      <div className="bg-surface-container-low rounded-lg p-3 shadow-md border border-outline-variant/30 flex flex-col gap-2.5">
        <div className="flex items-center justify-between font-label-mono-xs text-[11px]">
          <span className="font-semibold text-on-surface flex items-center gap-1">
            <span className="material-symbols-outlined text-primary text-[15px]">folder_zip</span>
            <span>Batch Job Queue & Manifest Inspector</span>
          </span>
          <span className="text-secondary bg-surface-container-lowest px-1.5 py-0.5 rounded text-[9px] font-bold">
            {batchJobs.length} Batches
          </span>
        </div>
        <div className="text-[9px] font-label-mono-xs text-outline">
          data/users/panos/projects/student_council_2026/batches/
        </div>

        <div className="flex flex-col gap-1.5 font-label-mono-xs text-[10px]">
          {batchJobs.map((batch) => (
            <div
              key={batch.id}
              className="bg-surface-container-lowest p-2 rounded border border-outline-variant/30 flex flex-col gap-1"
            >
              <div className="flex items-center justify-between">
                <span className="text-primary font-semibold">{batch.name}</span>
                <span
                  className={`px-1.5 py-0.2 rounded text-[9px] border ${
                    batch.status === 'Completed'
                      ? 'bg-secondary/10 text-secondary border-secondary/20'
                      : 'bg-amber-400/10 text-amber-300 border-amber-400/20 animate-pulse'
                  }`}
                >
                  {batch.status}
                </span>
              </div>
              <div className="flex items-center justify-between text-outline text-[9px]">
                <span>{batch.detail}</span>
                {batch.status === 'Completed' ? (
                  <button
                    onClick={() => downloadBatchZip(batch.id)}
                    className="hover:text-primary flex items-center gap-0.5 text-secondary transition-colors"
                    title="Download Batch ZIP"
                    type="button"
                  >
                    <span className="material-symbols-outlined text-[12px]">download</span>
                    <span>.zip</span>
                  </button>
                ) : (
                  <span className="text-amber-300 font-semibold">ETA: {batch.eta}</span>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Deliberation Telemetry Stream */}
      <div className="bg-surface-container-low rounded-lg p-3 shadow-md border border-outline-variant/30 flex flex-col gap-2">
        <div className="flex items-center justify-between font-label-mono-xs text-[11px]">
          <span className="font-semibold text-on-surface flex items-center gap-1">
            <span className="material-symbols-outlined text-secondary text-[15px]">terminal</span>
            <span>Deliberation Telemetry Stream</span>
          </span>
          <span className="w-1.5 h-1.5 rounded-full bg-secondary animate-ping"></span>
        </div>

        <div className="bg-surface-container-lowest rounded p-2 flex flex-col gap-1.5 font-label-mono-xs text-[9px] border border-outline-variant/30 text-on-surface-variant overflow-y-auto max-h-36">
          {telemetryLogs.map((log) => (
            <div key={log.id} className={`${log.colorClass} leading-tight`}>
              <span className="text-outline">[{log.timestamp}] {log.source} </span>
              {log.message}
            </div>
          ))}
        </div>
      </div>
    </section>
  );
};
