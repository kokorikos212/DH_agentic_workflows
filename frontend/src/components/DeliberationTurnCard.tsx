import type {
  DeliberationApopsisScore,
  DeliberationMemoryRetrieval,
  DeliberationTurnRecord,
} from '../api';
import { formatApopsisScore } from './apopsisFormat';
import MemoryTraceCell from './MemoryTraceCell';

export interface DeliberationTurnCardProps {
  record: DeliberationTurnRecord;
  /** The active speaker's frozen retrieval traces for this turn. */
  retrievals?: DeliberationMemoryRetrieval[];
  /** The observers' frozen retrieval traces for this turn; collapsed. */
  observerRetrievals?: DeliberationMemoryRetrieval[];
  /** Apopsis acceptance/quality for this turn, joined by `turn_index`. */
  apopsisScore?: Pick<
    DeliberationApopsisScore,
    'acceptance' | 'quality' | 'vote_count' | 'status'
  >;
}

const CHIP =
  'inline-flex max-w-full items-center truncate rounded-full border px-2 py-0.5 '
  + 'text-[9px] font-mono';

const ASPECT_CLASS: Record<string, string> = {
  incorrect: 'border-rose-500/40 bg-rose-500/10 text-rose-300',
  irrelevant: 'border-amber-500/40 bg-amber-500/10 text-amber-300',
  insufficient: 'border-sky-500/40 bg-sky-500/10 text-sky-300',
};

function chunkIds(rows: DeliberationMemoryRetrieval[]): string[] {
  return rows.flatMap(row => row.retrieved_chunk_ids);
}

function RetrievalRow({
  rows,
  observer = false,
}: {
  rows: DeliberationMemoryRetrieval[];
  observer?: boolean;
}) {
  if (rows.length === 0) return null;
  const ids = chunkIds(rows);
  const disabled = rows.every(row => row.reason === 'disabled');
  return (
    <div
      data-retrieval-row={observer ? 'observer' : 'active'}
      className="mt-2 flex flex-wrap items-center gap-1.5"
    >
      <span className="text-[9px] font-mono uppercase tracking-wider text-slate-500">
        {observer ? 'observer retrieval' : 'retrieval'}
      </span>
      {ids.map(id => (
        <span
          key={id}
          data-retrieval-chunk={id}
          className={`${CHIP} border-sky-500/30 bg-sky-500/10 text-sky-300`}
        >
          {id}
        </span>
      ))}
      {ids.length === 0 && (
        <span className={CHIP + ' border-slate-700 bg-slate-950 text-slate-500'}>
          {disabled ? 'memory disabled' : 'no chunks'}
        </span>
      )}
      <details className="w-full">
        <summary className="cursor-pointer text-[9px] font-mono text-slate-500 hover:text-slate-300">
          trace detail
        </summary>
        <ul className="mt-1 space-y-0.5 text-[9px] font-mono text-slate-500">
          {rows.map((row, index) => (
            <li key={`${row.agent_id}-${index}`}>
              {row.agent_id} · {row.reason || 'unknown'} · query{' '}
              <span className="text-slate-400">{row.query || '—'}</span>
            </li>
          ))}
        </ul>
      </details>
    </div>
  );
}

/** One committed deliberation turn with its evidence and retrieval provenance.
 *
 * Evidence ids are optional: an older envelope (or Increment 1) carries neither
 * array, and the chip row is then absent rather than empty. Retrieval ids are
 * joined by the parent from `run.json`, keyed by `(turn_index, agent_id)`. */
export default function DeliberationTurnCard({
  record,
  retrievals = [],
  observerRetrievals = [],
  apopsisScore,
}: DeliberationTurnCardProps) {
  const turn = record.turn;
  const verified = turn.evidence_ids ?? [];
  const rejected = turn.rejected_evidence_ids ?? [];
  const hasEvidence = verified.length > 0 || rejected.length > 0;
  const totalMs = record.timing?.turn_total_ms;
  const respondsTo = turn.responds_to ?? [];

  return (
    <article
      id={`deliberation-turn-${turn.index}`}
      data-agent-id={turn.agent_id}
      data-move={turn.move}
      className="rounded-xl border border-slate-800 bg-slate-900/70 p-3"
    >
      <header className="flex flex-wrap items-center gap-2">
        <span className="rounded-md border border-fuchsia-500/30 bg-fuchsia-500/10 px-1.5 py-0.5 text-[9px] font-mono uppercase tracking-wider text-fuchsia-300">
          Turn {turn.index}
        </span>
        <span className="text-xs font-semibold text-white">{turn.label}</span>
        <span className="text-[10px] font-mono text-slate-400">
          {turn.move} → {turn.target_concept}
        </span>
        {turn.relation && (
          <span
            data-turn-relation={turn.relation}
            title="Argumentation relation asserted by the speaker"
            className={`${CHIP} border-violet-500/40 bg-violet-500/10 text-violet-300`}
          >
            {turn.relation}
          </span>
        )}
        {turn.aspect && (
          <span
            data-turn-aspect={turn.aspect}
            title="Aspect in which this claim attacks its target"
            className={`${CHIP} ${
              ASPECT_CLASS[turn.aspect]
                ?? 'border-slate-600 bg-slate-900 text-slate-300'
            }`}
          >
            {turn.aspect}
          </span>
        )}
        {turn.assertion?.fallback && (
          <span
            data-turn-assertion-fallback="true"
            title="The provider answered with prose; the relation defaulted to a neutral response."
            className={`${CHIP} border-slate-700 bg-slate-950 text-slate-400`}
          >
            prose fallback
          </span>
        )}
        {record.cognitive_mode && (
          <span
            className={`${CHIP} ${
              record.cognitive_mode === 'SYSTEM_2'
                ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                : 'border-slate-700 bg-slate-950 text-slate-400'
            }`}
          >
            {record.cognitive_mode}
          </span>
        )}
        {turn.truncated && (
          <span
            data-turn-truncated="true"
            title={turn.repair_error
              ? `Reply hit the output budget; repair failed: ${turn.repair_error}`
              : 'Reply hit the output budget and could not be repaired.'}
            className={`${CHIP} border-rose-500/40 bg-rose-500/10 text-rose-300`}
          >
            truncated
          </span>
        )}
        {turn.repair && !turn.truncated && (
          <span
            data-turn-repair={turn.repair}
            title={`Repaired after: ${turn.repair}`}
            className={`${CHIP} border-amber-500/40 bg-amber-500/10 text-amber-300`}
          >
            repaired
          </span>
        )}
        {typeof totalMs === 'number' && (
          <span className="ml-auto text-[9px] font-mono text-slate-500">
            {totalMs} ms
          </span>
        )}
      </header>

      {turn.incoming_text && (
        <div className="mt-2 rounded-md border border-slate-800 bg-slate-950/60 px-2 py-1.5">
          <span className="text-[9px] font-mono uppercase tracking-wider text-slate-500">
            incoming claim
          </span>
          <p className="mt-1 whitespace-pre-wrap text-[11px] leading-relaxed text-slate-400">
            {turn.incoming_text}
          </p>
        </div>
      )}

      <p className="mt-2 whitespace-pre-wrap text-xs leading-relaxed text-slate-200">
        {turn.reply}
      </p>

      {record.rag && (
        <div
          data-rag-telemetry={record.rag.reason}
          className="mt-2 flex flex-wrap items-center gap-1.5 text-[9px] font-mono text-slate-500"
        >
          <span>rag {record.rag.reason}</span>
          <span>{record.rag.elapsed_ms} ms</span>
          <span>capital {record.rag.token_capital ?? '—'}</span>
        </div>
      )}

      {record.memory && record.memory.length > 0 && (
        <MemoryTraceCell traces={record.memory} />
      )}

      {respondsTo.length > 0 && (
        <div className="mt-2 flex flex-wrap items-center gap-1.5">
          <span className="text-[9px] font-mono uppercase tracking-wider text-slate-500">
            responds to
          </span>
          {respondsTo.map(target => (
            <span
              key={target}
              className={`${CHIP} border-slate-700 bg-slate-950 text-slate-400`}
            >
              {target}
            </span>
          ))}
        </div>
      )}

      {hasEvidence && (
        <div
          data-evidence-row="true"
          className="mt-2 flex flex-wrap items-center gap-1.5"
        >
          <span className="text-[9px] font-mono uppercase tracking-wider text-slate-500">
            evidence
          </span>
          {verified.map(id => (
            <span
              key={id}
              data-evidence-id={id}
              title="Verified evidence id"
              className={`${CHIP} border-emerald-500/40 bg-emerald-500/10 text-emerald-300`}
            >
              ✓ {id}
            </span>
          ))}
          {rejected.map(id => (
            <span
              key={id}
              data-rejected-evidence-id={id}
              title="Rejected evidence id"
              className={`${CHIP} border-rose-500/40 bg-rose-500/10 text-rose-300 line-through`}
            >
              {id}
            </span>
          ))}
        </div>
      )}

      {apopsisScore && (
        <div
          data-apopsis-row="true"
          className="mt-2 flex flex-wrap items-center gap-1.5"
        >
          <span className="text-[9px] font-mono uppercase tracking-wider text-slate-500">
            apopsis
          </span>
          <span
            data-apopsis-acceptance={formatApopsisScore(
              apopsisScore.acceptance)}
            title="Apopsis acceptance"
            className={`${CHIP} border-sky-500/40 bg-sky-500/10 text-sky-300`}
          >
            A {formatApopsisScore(apopsisScore.acceptance)}
          </span>
          <span
            data-apopsis-quality={formatApopsisScore(apopsisScore.quality)}
            title="Apopsis quality"
            className={`${CHIP} border-orange-500/40 bg-orange-500/10 text-orange-300`}
          >
            Q {formatApopsisScore(apopsisScore.quality)}
          </span>
          {(apopsisScore.status === 'unvoted'
            || apopsisScore.vote_count === 0) && (
            <span
              data-apopsis-vote-status="unvoted"
              className={`${CHIP} border-slate-700 bg-slate-950 text-slate-500`}
            >
              no votes
            </span>
          )}
        </div>
      )}

      <RetrievalRow rows={retrievals} />

      {observerRetrievals.length > 0 && (
        <details
          data-observer-retrievals="true"
          className="mt-2 text-[9px] font-mono text-slate-500"
        >
          <summary className="cursor-pointer hover:text-slate-300">
            observer retrievals ({observerRetrievals.length})
          </summary>
          <ul className="mt-1 space-y-1">
            {observerRetrievals.map((row, index) => (
              <li key={`${row.agent_id}-${index}`}>
                <span className="text-slate-400">{row.agent_id}</span> ·{' '}
                {row.reason || 'unknown'} ·{' '}
                {row.retrieved_chunk_ids.length > 0
                  ? row.retrieved_chunk_ids.join(', ')
                  : 'no chunks'}
              </li>
            ))}
          </ul>
        </details>
      )}
    </article>
  );
}
