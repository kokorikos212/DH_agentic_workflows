import { domSafe } from './domSafe';

const CLUSTERS = ['accept', 'reject', 'abstain'] as const;

const GROUPS: Record<(typeof CLUSTERS)[number], string> = {
  accept: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300',
  reject: 'border-rose-500/30 bg-rose-500/10 text-rose-300',
  abstain: 'border-slate-600 bg-slate-900 text-slate-400',
};

/** Observer stances grouped per turn, the APOPSIS stance-cluster strip. */
export default function ApopsisStanceClusters({
  clusters,
  labels,
}: {
  clusters: Record<string, Record<string, string[]>>;
  labels: Map<string, string>;
}) {
  const turns = Object.keys(clusters).sort(
    (left, right) => Number(left) - Number(right));
  return (
    <div
      id="apopsis-stance-clusters"
      className="min-w-0 self-start rounded-lg border border-slate-800 bg-slate-950/70 p-2.5"
    >
      <p className="text-[9px] font-mono uppercase tracking-wider text-slate-500">
        stance clusters
      </p>
      {turns.length === 0 ? (
        <p className="mt-1 text-[10px] text-slate-600">
          No observer stances yet.
        </p>
      ) : (
        <div className="mt-1.5 max-h-56 space-y-1.5 overflow-y-auto overflow-x-hidden pr-1">
          {turns.map(turn => (
            <div
              key={turn}
              id={`apopsis-cluster-turn-${domSafe(turn)}`}
              className="flex min-w-0 flex-wrap items-center gap-1"
            >
              <span className="mr-1 shrink-0 text-[9px] font-mono text-slate-500">
                turn {turn}
              </span>
              {CLUSTERS.every(
                cluster => (clusters[turn]?.[cluster] ?? []).length === 0) ? (
                <span className="rounded-full border border-slate-800 bg-slate-950 px-1.5 py-0.5 text-[9px] font-mono text-slate-600">
                  no votes
                </span>
              ) : CLUSTERS.map(cluster => {
                const agents = clusters[turn]?.[cluster] ?? [];
                const names = agents
                  .map(agent => labels.get(agent) ?? agent)
                  .join(', ');
                return (
                  <span
                    key={cluster}
                    title={names
                      ? `${cluster} ${agents.length}: ${names}`
                      : `${cluster} 0`}
                    className={`flex min-w-0 max-w-full items-center rounded-full border px-1.5 py-0.5 text-[9px] font-mono ${GROUPS[cluster]}`}
                  >
                    <span className="shrink-0">
                      {cluster} {agents.length}
                    </span>
                    {agents.length > 0 && (
                      <span className="ml-1 truncate text-slate-400">
                        {names}
                      </span>
                    )}
                  </span>
                );
              })}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
