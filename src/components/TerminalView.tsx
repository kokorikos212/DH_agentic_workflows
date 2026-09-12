import React, { useState, useRef, useEffect } from 'react';
import { RAW_TURTLE_SAMPLE } from '../data/initialData';

interface TerminalViewProps {
  onTriggerNotification: (msg: string) => void;
}

interface CommandHistoryItem {
  command: string;
  output: string;
  isError?: boolean;
}

export const TerminalView: React.FC<TerminalViewProps> = ({ onTriggerNotification }) => {
  const [history, setHistory] = useState<CommandHistoryItem[]>([
    {
      command: 'talos-status',
      output: `[TALOS DELIBERATIVE WORKBENCH v2.4-PROD]
Active Project: data/users/panos/projects/student_council_2026/
Active Buffer: Run #104 [Budget Debate 2026]
Triples Count: 142 (In-memory RDFLib triplestore)
Invariants: I (100% Connected), II (Filtered), III (Directed), IV (Normalized)
Hardware: GPU cuda:0 (32% load) | RAM: 11.4GB / 64GB
Type 'help' for available commands.`
    }
  ]);
  const [inputVal, setInputVal] = useState('');
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [history]);

  const handleCommand = (e: React.FormEvent) => {
    e.preventDefault();
    const cmd = inputVal.trim();
    if (!cmd) return;

    let output = '';
    const lower = cmd.toLowerCase();

    if (lower === 'help') {
      output = `Available Talos CLI commands:
  help                     Show this help menu
  status                   Show system, GPU, and RDFLib buffer status
  cat graph.ttl            Print canonical W3C Turtle serialized representation
  invariants audit         Validate Invariants I-IV on active graph buffer
  sparql run <preset_id>   Execute semantic query preset (1-5)
  welfare calculate        Compute damped deliberative welfare mass (Ω)
  batches list             Display all recorded batch ingestions
  clear                    Clear terminal screen
  echo <text>              Print text to console`;
    } else if (lower === 'clear') {
      setHistory([]);
      setInputVal('');
      return;
    } else if (lower === 'status' || lower === 'talos-status') {
      output = `Active Run: #104 [Budget Debate 2026]
142 Triples · 18 Nodes · 26 Edges · DuckDB Attached
Whisper Large-v3: Idle (cuda:0) · Bytez VLM: Ready`;
    } else if (lower === 'cat graph.ttl') {
      output = RAW_TURTLE_SAMPLE;
    } else if (lower.startsWith('invariants')) {
      output = `[INVARIANT AUDIT]
✔ Invariant I: 100% Connected (0 floating unlinked nodes). Transitive closure valid.
✔ Invariant II: Phatic noise filtered. 12 empty turns purged.
✔ Invariant III: Directed rebuttals verified (cosine similarity threshold: 0.70).
✔ Invariant IV: 3-7 word abstraction rule passed across 18 nodes.`;
    } else if (lower.startsWith('sparql run')) {
      output = `Query executed in 4ms against local RDFLib 142 triples.
Results:
  ?speaker="Rep. Alex"    ?pos="Computing Labs"    ?rebutCount=1
  ?speaker="Rep. Maria"   ?pos="Student Housing"   ?rebutCount=1
  ?speaker="Council Chair" ?pos="Balanced Split"    ?rebutCount=0`;
    } else if (lower.startsWith('welfare')) {
      output = `Deliberative Welfare Mass (Damped): Ω = 246.4
Minted Consensus Tokens: S = 123.2 QTV
QV Voting Weights:
  Rep. Maria: 7.36 v_i
  Rep. Alex:  6.84 v_i
  Council:    4.71 v_i`;
    } else if (lower.startsWith('batches')) {
      output = `BATCH_20260912_8F3A: Completed (38 speech acts)
BATCH_20260912_4D12: Ingesting ASR (14/38 chunks)
BATCH_20260911_9C01: Completed (24 speech acts)`;
    } else if (lower.startsWith('echo ')) {
      output = cmd.slice(5);
    } else {
      output = `Command not recognized: "${cmd}". Type 'help' for manual.`;
    }

    setHistory((prev) => [...prev, { command: cmd, output }]);
    setInputVal('');
    onTriggerNotification(`Executed CLI: ${cmd}`);
  };

  return (
    <div className="w-full bg-surface-container-lowest rounded-lg border border-outline-variant/30 p-4 font-label-mono-xs text-[11px] flex flex-col h-[calc(100vh-210px)] shadow-2xl">
      <div className="flex items-center justify-between pb-2 border-b border-surface-container mb-3 text-outline">
        <div className="flex items-center gap-2">
          <span className="w-2.5 h-2.5 rounded-full bg-secondary"></span>
          <span className="text-on-surface font-semibold">PTY Shell Sandbox: /bin/bash (isolated runner)</span>
        </div>
        <div className="flex items-center gap-3">
          <span>HOST: talos-delib-node0</span>
          <span>TTY: pts/3</span>
          <button
            onClick={() => setHistory([])}
            className="hover:text-primary transition-colors text-[10px]"
          >
            [Clear]
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto space-y-3 font-label-mono-xs leading-relaxed text-on-surface-variant pr-2">
        {history.map((item, idx) => (
          <div key={idx} className="space-y-1">
            <div className="flex items-center gap-2 text-primary font-semibold">
              <span className="text-secondary">panos@talos-delib:~$</span>
              <span>{item.command}</span>
            </div>
            <pre className="text-on-surface-variant bg-surface-container/30 p-2 rounded whitespace-pre-wrap font-label-mono-xs text-[10px]">
              {item.output}
            </pre>
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      <form onSubmit={handleCommand} className="mt-3 pt-2 border-t border-surface-container flex items-center gap-2">
        <span className="text-secondary font-bold font-label-mono-xs text-[11px]">panos@talos-delib:~$</span>
        <input
          type="text"
          value={inputVal}
          onChange={(e) => setInputVal(e.target.value)}
          placeholder="Type command (e.g., 'cat graph.ttl', 'invariants audit', 'sparql run 1', 'help')..."
          className="flex-1 bg-transparent text-primary font-label-mono-xs text-[11px] focus:outline-none placeholder:text-outline/50"
          autoFocus
        />
        <button
          type="submit"
          className="px-3 py-1 bg-surface-container hover:bg-surface-bright text-primary text-[10px] font-bold rounded border border-primary/30 transition-colors"
        >
          Send Enter ↵
        </button>
      </form>
    </div>
  );
};
