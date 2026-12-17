import type {
  ApopsisLiveAspectBreakdown,
  ApopsisLiveAspectScore,
} from '../api';

const ASPECT_ORDER = ['incorrect', 'irrelevant', 'insufficient'] as const;

const EM_DASH = '—';

export interface ApopsisAspectNode {
  aspects?: Record<string, ApopsisLiveAspectScore> | null;
}

function mean(values: number[]): number | null {
  if (values.length === 0) return null;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function contribution(
  nodes: ApopsisAspectNode[], aspect: string, key: 'dlg' | 'cng',
  weight: number,
): string {
  const values = nodes
    .map(node => node.aspects?.[aspect]?.[key])
    .filter((value): value is number => (
      typeof value === 'number' && Number.isFinite(value)))
  const average = mean(values);
  return average === null ? EM_DASH : (average * weight).toFixed(2);
}

/** The APOPSIS aspect ledger: votes, arguments and the weights they carry. */
export default function ApopsisAspectTable({
  breakdown,
  nodes,
}: {
  breakdown: Record<string, ApopsisLiveAspectBreakdown>;
  nodes: ApopsisAspectNode[];
}) {
  const aspects = ASPECT_ORDER.filter(aspect => aspect in breakdown);
  const extras = Object.keys(breakdown).filter(
    aspect => !ASPECT_ORDER.includes(aspect as typeof ASPECT_ORDER[number]));
  return (
    <div
      id="apopsis-aspect-table"
      className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5"
    >
      <p className="text-[9px] font-mono uppercase tracking-wider text-slate-500">
        aspect breakdown · local analysis
      </p>
      <div className="mt-1.5 overflow-x-auto">
        <table className="w-full border-collapse text-left text-[9px] font-mono">
          <thead>
            <tr className="text-slate-500">
              <th className="py-0.5 pr-2 font-normal">aspect</th>
              <th className="py-0.5 pr-2 font-normal">accept</th>
              <th className="py-0.5 pr-2 font-normal">reject</th>
              <th className="py-0.5 pr-2 font-normal">supports</th>
              <th className="py-0.5 pr-2 font-normal">attacks</th>
              <th className="py-0.5 pr-2 font-normal">w_acc</th>
              <th className="py-0.5 pr-2 font-normal">w_qua</th>
              <th className="py-0.5 pr-2 font-normal">ACC share</th>
              <th className="py-0.5 font-normal">QUA share</th>
            </tr>
          </thead>
          <tbody>
            {[...aspects, ...extras].map(aspect => {
              const row = breakdown[aspect];
              return (
                <tr
                  key={aspect}
                  id={`apopsis-aspect-${aspect}`}
                  className="border-t border-slate-800/70 text-slate-300"
                >
                  <td className="py-0.5 pr-2 text-slate-200">{aspect}</td>
                  <td className="py-0.5 pr-2">{row.accept}</td>
                  <td className="py-0.5 pr-2">{row.reject}</td>
                  <td className="py-0.5 pr-2">{row.supports}</td>
                  <td className="py-0.5 pr-2">{row.attacks}</td>
                  <td className="py-0.5 pr-2 text-slate-400">
                    {row.weight_acc.toFixed(1)}
                  </td>
                  <td className="py-0.5 pr-2 text-slate-400">
                    {row.weight_qua.toFixed(1)}
                  </td>
                  <td className="py-0.5 pr-2 text-cyan-300/80">
                    {contribution(nodes, aspect, 'dlg', row.weight_acc)}
                  </td>
                  <td className="py-0.5 text-violet-300/80">
                    {contribution(nodes, aspect, 'cng', row.weight_qua)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="mt-1 text-[8px] font-mono text-slate-600">
        unscoped = votes/edges without an aspect tag (counted once, not
        duplicated across aspects)
      </p>
    </div>
  );
}
