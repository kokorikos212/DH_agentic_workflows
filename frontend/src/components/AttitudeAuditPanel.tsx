/** Read-only pre/post attitude panel for the Experiment Console.
 *
 * The panel never edits a survey. It shows the same instrument, each agent's
 * mean pre/post position, the per-agent shift, and the run-level polarization
 * variance delta. Streamed `attitude` events fill the table while a run is
 * still in progress; the final `attitude_audit` replaces them with the
 * validated aggregate.
 */
import type {
  ExperimentAttitudeAudit,
  ExperimentAttitudeEvent,
} from '../api';

interface Props {
  audit: ExperimentAttitudeAudit | null;
  events?: ExperimentAttitudeEvent[];
}

function mean(values: Record<string, number>): number {
  const numbers = Object.values(values);
  if (numbers.length === 0) return 0;
  return numbers.reduce((sum, value) => sum + value, 0) / numbers.length;
}

function signed(value: number): string {
  return `${value >= 0 ? '+' : ''}${value.toFixed(2)}`;
}

export default function AttitudeAuditPanel({ audit, events = [] }: Props) {
  if (!audit && events.length === 0) return null;
  const questionnaire = audit?.questionnaire;
  const pre = questionnaire?.pre_deliberation_survey ?? {};
  const post = questionnaire?.post_deliberation_survey ?? {};
  const shifts = questionnaire?.stance_shift_vector ?? {};
  const agentIds = Array.from(new Set([...Object.keys(pre), ...Object.keys(post)]))
    .sort();
  const axes = audit?.instrument.axes ?? [];
  const latestEvents = new Map<string, ExperimentAttitudeEvent>();
  for (const event of events) latestEvents.set(`${event.stage}:${event.agent_id}`, event);

  return (
    <section
      data-attitude-audit
      className="rounded-lg border border-cyan-900/60 bg-cyan-950/20 p-3"
    >
      <header className="flex flex-wrap items-baseline gap-2">
        <h3 className="text-[12px] font-semibold text-cyan-200">
          Attitude measurement
        </h3>
        <span className="font-mono text-[10px] text-slate-400">
          {audit?.instrument.instrument_id ?? 'survey in progress'}
        </span>
        {questionnaire ? (
          <span className="ml-auto font-mono text-[10px] text-slate-300">
            mean |Δs| {questionnaire.mean_abs_stance_shift.toFixed(2)} · ΔVar{' '}
            {signed(questionnaire.polarization_variance_delta)}
          </span>
        ) : null}
      </header>
      {axes.length > 0 ? (
        <p className="mt-1 text-[10px] leading-relaxed text-slate-400">
          {axes.map(axis => `${axis.label_en} (${axis.axis_id})`).join(' · ')}
        </p>
      ) : null}
      {questionnaire ? (
        <div className="mt-2 overflow-auto">
          <table className="w-full min-w-[520px] border-collapse text-[11px]">
            <thead>
              <tr className="text-left text-slate-400">
                <th className="py-1 pr-2 font-medium">Agent</th>
                <th className="py-1 pr-2 font-medium">Pre mean</th>
                <th className="py-1 pr-2 font-medium">Post mean</th>
                <th className="py-1 pr-2 font-medium">Δs</th>
                <th className="py-1 pr-2 font-medium">Pre → post variance</th>
              </tr>
            </thead>
            <tbody>
              {agentIds.map(agentId => {
                const preMean = pre[agentId] ? mean(pre[agentId].scores) : null;
                const postMean = post[agentId] ? mean(post[agentId].scores) : null;
                const shift = preMean !== null && postMean !== null
                  ? postMean - preMean
                  : null;
                return (
                  <tr key={agentId} className="border-t border-slate-800/80">
                    <td className="py-1 pr-2 font-mono text-slate-200">{agentId}</td>
                    <td className="py-1 pr-2 text-slate-300">
                      {preMean === null ? '—' : preMean.toFixed(2)}
                    </td>
                    <td className="py-1 pr-2 text-slate-300">
                      {postMean === null ? '—' : postMean.toFixed(2)}
                    </td>
                    <td className={`py-1 pr-2 font-mono ${
                      shift === null ? 'text-slate-500'
                        : shift > 0 ? 'text-emerald-300'
                          : shift < 0 ? 'text-rose-300' : 'text-slate-300'
                    }`}>
                      {shift === null ? '—' : signed(shift)}
                    </td>
                    <td className="py-1 pr-2 font-mono text-slate-400">
                      {questionnaire.pre_variance.toFixed(2)} →{' '}
                      {questionnaire.post_variance.toFixed(2)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <ul className="mt-1 space-y-1 text-[10px] text-slate-400">
          {Array.from(latestEvents.values()).map(event => (
            <li key={`${event.stage}:${event.agent_id}`}>
              {event.stage === 'pre' ? 'Pre' : 'Post'} · {event.label} ·{' '}
              {mean(event.vector.scores).toFixed(2)}
            </li>
          ))}
        </ul>
      )}
      {audit?.value_anchors && Object.keys(audit.value_anchors).length > 0 ? (
        <details className="mt-2 text-[10px] text-slate-400">
          <summary className="cursor-pointer">Value anchors</summary>
          <ul className="mt-1 space-y-1">
            {Object.entries(audit.value_anchors).map(([agentId, anchors]) => (
              <li key={agentId}>
                <span className="font-mono text-slate-300">{agentId}</span>
                {anchors.length > 0 ? `: ${anchors.join(' · ')}` : ': no archive hit'}
              </li>
            ))}
          </ul>
        </details>
      ) : null}
    </section>
  );
}
