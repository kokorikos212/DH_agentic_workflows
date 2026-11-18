/** Proof surface for the Apopsis panel against real run files.
 *
 * The harness writes receipt/scores fixtures into a temp vault and points this
 * page at one run folder, so the panel reads through the same sandbox endpoint
 * it uses in the studio. The turn envelopes are presentation fixtures: the
 * panel only needs `index` and `label` to join and label scores. */
import { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  readDeliberationApopsis,
  type DeliberationApopsisRead,
  type DeliberationTurnRecord,
} from './api';
import DeliberationApopsisPanel from './components/DeliberationApopsisPanel';
import './index.css';

const LABELS = ['Habermas', 'Wittgenstein', 'Newton', 'Konstantopoulou'];
const AGENTS = [
  'habermas_agent', 'wittgenstein_agent', 'newton_agent',
  'zoe_konstantopoulou_agent',
];

function fixtureTurns(count: number): DeliberationTurnRecord[] {
  return Array.from({ length: count }, (_, offset) => {
    const index = offset + 1;
    return {
      turn: {
        index,
        id: `turn_${String(index).padStart(3, '0')}`,
        speaker: LABELS[offset % LABELS.length],
        agent_id: AGENTS[offset % AGENTS.length],
        label: LABELS[offset % LABELS.length],
        move: 'Initial Stance',
        target_concept: 'Legitimacy',
        ontology_hint: 'ibis:Position',
        reply: `Fixture turn ${index}.`,
        responds_to: [],
        relation: 'ibis:respondsTo',
        char_count: 16,
        max_chars: 120,
        truncated: false,
      },
      timing: { turn_total_ms: 10 },
    };
  });
}

function ApopsisFixture() {
  const params = new URLSearchParams(window.location.search);
  const user = params.get('user') ?? '';
  const project = params.get('project') ?? '';
  const run = params.get('run') ?? '';
  const turns = Math.max(1, Number(params.get('turns') ?? '4') || 4);
  const theme = params.get('theme') === 'light' ? 'light' : 'dark';
  const [read, setRead] = useState<DeliberationApopsisRead | null>(null);
  const [nonce, setNonce] = useState(0);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme;
  }, [theme]);

  useEffect(() => {
    let cancelled = false;
    setRead(null);
    readDeliberationApopsis(user, project, run)
      .then(result => {
        if (!cancelled) setRead(result);
      })
      .catch(error => {
        if (!cancelled) {
          setRead({
            state: 'error',
            error: error instanceof Error ? error.message : String(error),
          });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [user, project, run, nonce]);

  return (
    <div
      id="apopsis-fixture"
      className="min-h-screen p-6"
      style={{
        background: theme === 'light' ? '#fcfcfb' : '#020617',
        colorScheme: theme,
      }}
    >
      <DeliberationApopsisPanel
        user={user}
        project={project}
        runDir={run}
        turns={fixtureTurns(turns)}
        read={read}
        onReload={() => setNonce(value => value + 1)}
      />
    </div>
  );
}

createRoot(document.getElementById('proof-root')!).render(<ApopsisFixture />);
