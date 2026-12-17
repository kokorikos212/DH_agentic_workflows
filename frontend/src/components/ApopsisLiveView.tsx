import type {
  ApopsisLiveArgument,
  ApopsisLivePosition,
  ApopsisLiveSnapshot,
  ApopsisLiveSource,
  ApopsisLiveStatus,
  ApopsisLiveVote,
} from '../api';
import ApopsisAspectTable from './ApopsisAspectTable';
import ApopsisScoreChart from './ApopsisScoreChart';
import ApopsisStanceClusters from './ApopsisStanceClusters';
import { formatApopsisScore, formatApopsisMean } from './apopsisFormat';
import { APOPSIS_PANEL_CSS, AspectTag, scoreClass } from './apopsisUi';
import { domSafe } from './domSafe';

export type ApopsisLiveViewStatus = ApopsisLiveStatus | 'waiting' | 'off';

export interface ApopsisLiveRosterAgent {
  agent_id: string;
  label: string;
  role: string;
}

export interface ApopsisLiveViewProps {
  snapshot: ApopsisLiveSnapshot | null;
  issue: string;
  roster: ApopsisLiveRosterAgent[];
  source: ApopsisLiveSource | null;
  status: ApopsisLiveViewStatus;
  warnings?: string[];
  artifacts?: Record<string, string> | null;
}

const STATUS_CLASS: Record<ApopsisLiveViewStatus, string> = {
  waiting: 'border-slate-700 bg-slate-950 text-slate-400',
  submitted: 'border-sky-500/40 bg-sky-500/10 text-sky-300',
  scored: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300',
  partial: 'border-amber-500/40 bg-amber-500/10 text-amber-300',
  failed: 'border-rose-500/40 bg-rose-500/10 text-rose-300',
  off: 'border-slate-700 bg-slate-950 text-slate-500',
};

const CARD =
  'rounded-lg border border-slate-800 bg-slate-950/70 p-2.5';

function targetLabel(argument: ApopsisLiveArgument): string {
  const to = String(argument.to ?? '');
  const turn = to.match(/(\d+)$/);
  if (to.startsWith('position:') && turn) return `turn ${Number(turn[1])}`;
  if (to.startsWith('issue:')) return 'issue';
  return argument.target || 'target';
}

function ArgumentCard({
  argument,
}: {
  argument: ApopsisLiveArgument;
}) {
  return (
    <div
      id={`apopsis-argument-${domSafe(argument.key)}`}
      data-apopsis-argument={argument.key}
      data-apopsis-mapping={argument.mapping ?? ''}
      className="rounded-md border border-slate-800/80 bg-slate-900/60 p-2"
    >
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-[9px] font-mono uppercase tracking-wider text-slate-400">
          {argument.mapping === 'supports' ? 'pro' : 'con'}
        </span>
        <span className="text-[10px] font-mono text-slate-400">
          {argument.source_relation || argument.mapping || 'argument'}
        </span>
        <span className="text-[10px] text-slate-300">
          → {targetLabel(argument)}
        </span>
        {argument.annotation && (
          <span className="rounded-full border border-violet-500/30 bg-violet-500/10 px-1.5 py-0.5 text-[9px] font-mono text-violet-300">
            {argument.annotation}
          </span>
        )}
        <AspectTag aspect={argument.aspect} />
        <span className="ml-auto flex items-center gap-1.5 font-mono text-[9px]">
          <span
            id={`apopsis-acc-${domSafe(argument.key)}`}
            data-apopsis-score-source={argument.score_source ?? ''}
            className={scoreClass(argument.score_source)}
          >
            ACC {formatApopsisScore(argument.acceptance)}
          </span>
          <span
            id={`apopsis-qua-${domSafe(argument.key)}`}
            data-apopsis-score-source={argument.score_source ?? ''}
            className={scoreClass(argument.score_source)}
          >
            QUA {formatApopsisScore(argument.quality)}
          </span>
          {(argument.status === 'unvoted' || argument.vote_count === 0) && (
            <span
              data-apopsis-vote-status="unvoted"
              className="rounded-full border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-[8px] font-mono text-slate-500"
            >
              no votes
            </span>
          )}
          {argument.score_source === 'analysis' && (
            <span className="rounded border border-slate-700 px-1 text-[8px] text-slate-500">
              local analysis
            </span>
          )}
        </span>
      </div>
      {(argument.evidence_ids?.length ?? 0) > 0 && (
        <div className="mt-1 flex flex-wrap gap-1">
          {argument.evidence_ids?.map(id => (
            <span
              key={id}
              data-apopsis-evidence={id}
              className="rounded-full border border-teal-500/30 bg-teal-500/10 px-1.5 py-0.5 text-[9px] font-mono text-teal-300"
            >
              {id}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

function PositionCard({
  position,
  arguments: outgoing,
  votes,
  labels,
}: {
  position: ApopsisLivePosition;
  arguments: ApopsisLiveArgument[];
  votes: ApopsisLiveVote[];
  labels: Map<string, string>;
}) {
  const pro = outgoing.filter(item => item.mapping === 'supports');
  const con = outgoing.filter(item => item.mapping !== 'supports');
  const unvoted = position.status === 'unvoted'
    || position.vote_count === 0
    || (position.status == null && position.vote_count == null
        && votes.length === 0);
  return (
    <article
      id={`apopsis-position-${position.turn_index}`}
      data-apopsis-turn={position.turn_index}
      className="rounded-xl border border-slate-800 bg-slate-900/70 p-2.5"
    >
      <header className="flex flex-wrap items-center gap-1.5">
        <span className="rounded-md border border-fuchsia-500/30 bg-fuchsia-500/10 px-1.5 py-0.5 text-[9px] font-mono uppercase tracking-wider text-fuchsia-300">
          position {position.turn_index}
        </span>
        <span className="text-xs font-semibold text-white">
          {position.speaker || position.agent_id || position.label || 'speaker'}
        </span>
        <span className="text-[10px] font-mono text-slate-500">
          {position.move || 'move'} → {position.target_concept || 'concept'}
        </span>
        <span className="ml-auto flex flex-wrap items-center gap-1.5 font-mono text-[9px]">
          <span
            id={`apopsis-acc-${position.turn_index}`}
            data-apopsis-acceptance={formatApopsisScore(position.acceptance)}
            data-apopsis-score-source={position.score_source ?? ''}
            className={scoreClass(position.score_source)}
          >
            ACC {formatApopsisScore(position.acceptance)}
          </span>
          <span
            id={`apopsis-qua-${position.turn_index}`}
            data-apopsis-quality={formatApopsisScore(position.quality)}
            data-apopsis-score-source={position.score_source ?? ''}
            className={scoreClass(position.score_source)}
          >
            QUA {formatApopsisScore(position.quality)}
          </span>
          {unvoted && (
            <span
              data-apopsis-vote-status="unvoted"
              className="rounded-full border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-[8px] font-mono text-slate-500"
            >
              no votes
            </span>
          )}
        </span>
      </header>

      <p className="mt-1.5 whitespace-pre-wrap text-xs leading-relaxed text-slate-200">
        {position.claim || 'Position claim not reported.'}
      </p>

      {votes.length > 0 && (
        <div className="mt-1.5 flex flex-wrap items-center gap-1">
          <span className="text-[9px] font-mono uppercase tracking-wider text-slate-500">
            observer votes
          </span>
          {votes.map(vote => (
            <span
              key={vote.key}
              id={`apopsis-vote-${domSafe(vote.agent_id)}${
                vote.turn_index === 1 ? '' : `-${vote.turn_index}`}`}
              data-apopsis-vote={vote.vote ?? vote.stance ?? ''}
              className={`inline-flex items-center gap-1 rounded-full border px-1.5 py-0.5 text-[9px] font-mono ${
                (vote.vote ?? vote.stance) === 'accept'
                  ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                  : (vote.vote ?? vote.stance) === 'reject'
                    ? 'border-rose-500/30 bg-rose-500/10 text-rose-300'
                    : 'border-slate-600 bg-slate-900 text-slate-400'
              }`}
            >
              {labels.get(vote.agent_id) ?? vote.agent_id}
              <span className="text-slate-400">
                {vote.vote ?? vote.stance ?? 'vote'}
              </span>
              <AspectTag aspect={vote.aspect} />
            </span>
          ))}
        </div>
      )}

      {(pro.length > 0 || con.length > 0) && (
        <div className="mt-2 space-y-1.5 border-l border-slate-800 pl-2">
          {pro.length > 0 && (
            <div>
              <p className="mb-1 text-[9px] font-mono uppercase tracking-wider text-emerald-400/80">
                pro
              </p>
              <div className="space-y-1">
                {pro.map(argument => (
                  <ArgumentCard
                    key={argument.key}
                    argument={argument}
                  />
                ))}
              </div>
            </div>
          )}
          {con.length > 0 && (
            <div>
              <p className="mb-1 text-[9px] font-mono uppercase tracking-wider text-rose-400/80">
                con
              </p>
              <div className="space-y-1">
                {con.map(argument => (
                  <ArgumentCard
                    key={argument.key}
                    argument={argument}
                  />
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </article>
  );
}

function metricReading(
  metric: ApopsisLiveSnapshot['metrics'][string],
): { label: string; value: string } | null {
  const row = metric.rows[0] ?? [];
  const numbers = metric.columns
    .map((label, index) => {
      const value = row[index];
      if (typeof value === 'number' && Number.isFinite(value)) {
        return { label, value: String(value) };
      }
      if (typeof value === 'string'
          && /^-?\d+(?:\.\d+)?$/.test(value.trim())) {
        return { label, value: value.trim() };
      }
      return null;
    })
    .filter((item): item is { label: string; value: string } => item !== null);
  if (numbers.length === 0) return null;
  const preferred = numbers.find(item => (
    /dqi|score|centrality|reciprocity|divergence|justification|composite|mean|rate|second|time/i
      .test(item.label)));
  return preferred ?? numbers[numbers.length - 1];
}

function MetricCard({
  name,
  metric,
}: {
  name: string;
  metric: ApopsisLiveSnapshot['metrics'][string];
}) {
  const reading = metric.ok ? metricReading(metric) : null;
  return (
    <div
      id={`apopsis-metric-${domSafe(name)}`}
      className="rounded-md border border-slate-800 bg-slate-900/60 p-1.5"
    >
      <p className="text-[9px] font-mono uppercase tracking-wider text-slate-500">
        {name}
      </p>
      {reading ? (
        <>
          <p className="mt-0.5 text-sm font-semibold text-slate-200">
            {reading.value}
          </p>
          <p className="truncate text-[8px] font-mono text-slate-500">
            {reading.label}
          </p>
        </>
      ) : (
        <p className="mt-0.5 text-[10px] font-mono text-slate-400">
          {metric.ok ? 'no numeric value yet' : metric.error ?? 'not available'}
        </p>
      )}
      <p className="text-[8px] font-mono text-slate-600">
        {metric.rows.length} row{metric.rows.length === 1 ? '' : 's'}
      </p>
    </div>
  );
}

/** The live APOPSIS surface: issue, roster, two-level tree, aspects, metrics. */
export default function ApopsisLiveView({
  snapshot,
  issue,
  roster,
  source,
  status,
  warnings = [],
  artifacts = null,
}: ApopsisLiveViewProps) {
  const agents = snapshot?.roster.agents?.length
    ? snapshot.roster.agents
    : roster;
  const labels = new Map(agents.map(agent => [agent.agent_id, agent.label]));
  const stage = snapshot?.stage ?? 1;
  const stageText = stage === 2
    ? 'Stage 2: Pro/Con & Aspect Voting'
    : 'Stage 1: Positions';
  const sourceText = source === 'local'
    ? 'Local s-mDiCE engine'
    : source === 'remote'
      ? 'Remote Apopsis'
      : '—';
  const positions = [...(snapshot?.positions ?? [])].sort(
    (left, right) => left.turn_index - right.turn_index);
  const argumentsFor = (position: ApopsisLivePosition) => (
    snapshot?.arguments ?? []
  ).filter(item => item.from_position === position.key);
  const votesFor = (position: ApopsisLivePosition) => (
    snapshot?.votes ?? []
  ).filter(item => item.turn_index === position.turn_index);
  const issueLabel = snapshot?.issue.label || issue || 'Deliberation';
  const scoreRows = positions.map(position => ({
    index: position.turn_index,
    label: position.speaker || position.label
      || `Turn ${position.turn_index}`,
    acceptance: position.acceptance,
    quality: position.quality,
  }));
  const votedTurns = snapshot?.voted_turns
    ?? snapshot?.positions.filter(position => (
      position.status === 'voted'
      || (position.vote_count ?? 0) > 0)).length
    ?? 0;
  const totalTurns = snapshot?.total_turns ?? snapshot?.positions.length ?? 0;

  return (
    <section
      id="apopsis-live"
      data-apopsis-live-status={status}
      className="apopsis-panel rounded-xl border border-cyan-900/50 bg-slate-950/80 p-3"
    >
      <style>{APOPSIS_PANEL_CSS}</style>
      <header className="flex flex-wrap items-center gap-2 border-b border-slate-800 pb-2">
        <span className="text-[9px] font-mono uppercase tracking-[0.2em] text-cyan-400/80">
          apopsis live
        </span>
        <h3 className="min-w-0 flex-1 truncate text-xs font-semibold text-white">
          {issueLabel}
        </h3>
        <span
          id="apopsis-stage"
          data-stage={stage}
          className={`rounded-full border px-2 py-0.5 text-[9px] font-mono ${
            stage === 2
              ? 'border-violet-500/40 bg-violet-500/10 text-violet-300'
              : 'border-cyan-500/40 bg-cyan-500/10 text-cyan-300'
          }`}
        >
          {stageText}
        </span>
        <span
          id="apopsis-live-source"
          className={`rounded-full border px-2 py-0.5 text-[9px] font-mono ${
            source === 'local'
              ? 'border-fuchsia-500/40 bg-fuchsia-500/10 text-fuchsia-300'
              : source === 'remote'
                ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                : 'border-slate-700 bg-slate-950 text-slate-500'
          }`}
        >
          {sourceText}
        </span>
        <span
          id="apopsis-live-status"
          className={`rounded-full border px-2 py-0.5 text-[9px] font-mono ${STATUS_CLASS[status]}`}
        >
          {status}
        </span>
      </header>

      {snapshot && (
        <p className="mt-1 text-[9px] font-mono text-slate-500">
          {source === 'remote'
            ? 'positions: remote service · arguments, aspects and metrics: local analysis'
            : 'all scores: local s-mDiCE engine'}
        </p>
      )}

      <div className="mt-1.5 flex flex-wrap gap-1">
        {agents.map(agent => (
          <span
            key={agent.agent_id}
            className={`rounded-full border px-1.5 py-0.5 text-[9px] font-mono ${
              agent.role === 'speaker'
                ? 'border-fuchsia-500/30 bg-fuchsia-500/10 text-fuchsia-300'
                : 'border-slate-700 bg-slate-900 text-slate-400'
            }`}
          >
            {agent.label || agent.agent_id}
          </span>
        ))}
      </div>

      {!snapshot ? (
        <p className="mt-2 text-[10px] text-slate-500">
          {status === 'off'
            ? 'Live Apopsis scoring is off; the read-only panel is shown.'
            : status === 'failed'
              ? 'The live view has no snapshot yet.'
              : 'Waiting for the first committed turn…'}
        </p>
      ) : (
        <>
          <div className="mt-2 grid grid-cols-2 gap-1.5 sm:grid-cols-4">
            <div className={CARD}>
              <p className="text-[9px] font-mono uppercase text-slate-500">
                acceptance mean
              </p>
              <p className="text-sm font-semibold text-cyan-200">
                {formatApopsisMean(snapshot.acceptance_mean)}
              </p>
              <p className="text-[8px] font-mono text-slate-500">
                median {formatApopsisMean(snapshot.acceptance_median)}
              </p>
            </div>
            <div className={CARD}>
              <p className="text-[9px] font-mono uppercase text-slate-500">
                quality mean
              </p>
              <p className="text-sm font-semibold text-violet-200">
                {formatApopsisMean(snapshot.quality_mean)}
              </p>
              <p className="text-[8px] font-mono text-slate-500">
                median {formatApopsisMean(snapshot.quality_median)}
              </p>
            </div>
            <div className={CARD}>
              <p className="text-[9px] font-mono uppercase text-slate-500">
                voted turns
              </p>
              <p
                id="apopsis-voted-turns"
                className="text-sm font-semibold text-slate-200"
              >
                {votedTurns} / {totalTurns}
              </p>
              <p className="text-[8px] font-mono text-slate-500">
                unvoted turns show — / no votes
              </p>
            </div>
            <div className={CARD}>
              <p className="text-[9px] font-mono uppercase text-slate-500">
                observers / votes
              </p>
              <p className="text-sm font-semibold text-slate-200">
                {snapshot.roster.observers.length} / {snapshot.votes.length}
              </p>
            </div>
          </div>

          <div className="mt-2 max-h-[430px] space-y-2 overflow-y-auto pr-1">
            {positions.length === 0 ? (
              <p className="rounded-lg border border-dashed border-slate-800 px-3 py-3 text-center text-[10px] text-slate-600">
                Positions appear after the first turn commits.
              </p>
            ) : positions.map(position => (
              <PositionCard
                key={position.key}
                position={position}
                arguments={argumentsFor(position)}
                votes={votesFor(position)}
                labels={labels}
              />
            ))}
          </div>

          <div className="mt-2 grid grid-cols-1 gap-1.5 lg:grid-cols-3">
            <div className="lg:col-span-2">
              <ApopsisAspectTable
                breakdown={snapshot.aspect_breakdown}
                nodes={[...snapshot.positions, ...snapshot.arguments]}
              />
            </div>
            <ApopsisStanceClusters
              clusters={snapshot.stance_clusters}
              labels={labels}
            />
          </div>

          <div id="apopsis-metrics" className="mt-2">
            <p className="text-[9px] font-mono uppercase tracking-wider text-slate-500">
              discourse metrics · local graph
            </p>
            <div className="mt-1 grid grid-cols-2 gap-1.5 sm:grid-cols-3">
              {Object.entries(snapshot.metrics).map(([name, metric]) => (
                <MetricCard key={name} name={name} metric={metric} />
              ))}
            </div>
          </div>

          <div
            id="apopsis-per-turn-scores"
            className="mt-2 rounded-lg border border-slate-800 bg-slate-950/70 p-2.5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-[9px] font-mono uppercase tracking-wider text-slate-500">
                per-turn scores
              </p>
              <span className="text-[8px] font-mono text-slate-500">
                acceptance · quality
              </span>
            </div>
            <div className="mt-1 overflow-x-auto">
              <div
                style={{
                  minWidth: `${Math.max(320, scoreRows.length * 24)}px`,
                }}
              >
                <ApopsisScoreChart rows={scoreRows} />
              </div>
            </div>
          </div>
        </>
      )}

      {warnings.length > 0 && (
        <ul
          id="apopsis-live-warnings"
          className="mt-2 space-y-0.5 text-[9px] font-mono text-amber-300/80"
        >
          {warnings.map(warning => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      )}

      {artifacts && Object.keys(artifacts).length > 0 && (
        <div className="mt-2 flex flex-wrap gap-1.5 text-[8px] font-mono text-slate-500">
          {Object.entries(artifacts).map(([key, name]) => (
            <span key={key} className="rounded border border-slate-800 px-1 py-0.5">
              {key}: {name}
            </span>
          ))}
        </div>
      )}
    </section>
  );
}
