/** Presentation proof for the deliberation turn card's evidence chips.
 *
 * Increment 2 emits `evidence_ids`/`rejected_evidence_ids`; until it merges,
 * this page renders the real card against a recorded turn envelope so the
 * chip classes are exercised in a real browser. It is not evidence that the
 * backend emits the ids — the E2E harness says so explicitly. An older
 * envelope with neither array must render no evidence row. */
import { createRoot } from 'react-dom/client';
import type { DeliberationTurnRecord } from './api';
import DeliberationTurnCard from './components/DeliberationTurnCard';
import './index.css';

const NEW_TURN: DeliberationTurnRecord = {
  turn: {
    index: 1,
    id: 'turn_001',
    speaker: 'Habermas',
    agent_id: 'Habermas',
    label: 'Jürgen Habermas',
    move: 'Initial Stance',
    target_concept: 'Legitimacy',
    ontology_hint: 'ibis:Position',
    reply: 'Legitimacy requires communicative power.',
    responds_to: ['topic'],
    relation: 'ibis:respondsTo',
    char_count: 45,
    max_chars: 100,
    truncated: false,
    evidence_ids: ['evidence-7'],
    rejected_evidence_ids: ['evidence-9'],
  },
  timing: { turn_total_ms: 12.5 },
};

const OLD_TURN: DeliberationTurnRecord = {
  turn: {
    ...NEW_TURN.turn,
    index: 2,
    id: 'turn_002',
    label: 'Ludwig Wittgenstein',
    reply: 'An older envelope carries no evidence ids.',
    evidence_ids: undefined,
    rejected_evidence_ids: undefined,
  },
  timing: { turn_total_ms: 4.25 },
};

function TurnFixture() {
  return (
    <div id="turn-fixture" className="space-y-3 bg-slate-950 p-4 text-slate-200">
      <div id="turn-fixture-new">
        <DeliberationTurnCard
          record={NEW_TURN}
          retrievals={[{
            turn: 1,
            role: 'active',
            agent_id: 'Habermas',
            query: 'Legitimacy',
            reason: 'retrieved',
            retrieved_chunk_ids: ['Habermas-001'],
          }]}
        />
      </div>
      <div id="turn-fixture-old">
        <DeliberationTurnCard record={OLD_TURN} />
      </div>
    </div>
  );
}

createRoot(document.getElementById('proof-root')!).render(<TurnFixture />);
