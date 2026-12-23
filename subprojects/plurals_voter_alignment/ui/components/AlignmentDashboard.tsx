import {
  AlertCircle,
  BarChart3,
  ChevronDown,
  Info,
  Loader2,
  Quote,
  RefreshCw,
} from 'lucide-react';
import {
  CLAIM_CATEGORY_CLASSES,
  CLAIM_CATEGORY_LABELS,
  formatSigned,
  primaryAnswer,
  type AlignmentMetrics,
  type AnswerMap,
  type Questionnaire,
  type ReverseQuestion,
} from '../api';

interface AlignmentDashboardProps {
  questionnaire: Questionnaire;
  answers: AnswerMap;
  metrics: AlignmentMetrics | null;
  evaluating: boolean;
  error: string | null;
  includeRationaleSimilarity: boolean;
  onIncludeRationaleSimilarityChange: (value: boolean) => void;
  onEvaluate: () => void;
}

function displayMetric(
  value: number | null | undefined,
  digits = 1,
  suffix = '',
): string {
  if (value === null || value === undefined) return '—';
  return `${value.toFixed(digits)}${suffix}`;
}

function StatCard({
  label,
  value,
  hint,
  accent = 'text-cyan-300',
}: {
  label: string;
  value: string;
  hint: string;
  accent?: string;
}) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
      <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
        {label}
      </div>
      <div className={`mt-1 text-2xl font-bold tabular-nums ${accent}`}>
        {value}
      </div>
      <div className="mt-1 text-[10px] leading-snug text-slate-500">{hint}</div>
    </div>
  );
}

function QuestionBreakdownRow({
  question,
  index,
  answers,
}: {
  question: ReverseQuestion;
  index: number;
  answers: AnswerMap;
}) {
  const primary = primaryAnswer(question.id, answers);
  const politicianStance = question.politician_stance;
  const politicianLabel = formatSigned(politicianStance);
  const politicianHint =
    politicianStance > 0
      ? 'Affirms q_pos'
      : politicianStance < 0
        ? 'Rejects q_pos'
        : 'Neutral';

  let signalLabel = '—';
  let signalClass = 'text-slate-500';
  let delta: string | null = null;

  if (primary.state === 'answered' && primary.stance !== null) {
    delta = Math.abs(primary.stance - politicianStance).toFixed(2);
    if (
      Math.abs(primary.stance) <= 1e-9 ||
      Math.abs(politicianStance) <= 1e-9
    ) {
      signalLabel = 'Neutral';
      signalClass = 'text-slate-400';
    } else if ((primary.stance > 0) === (politicianStance > 0)) {
      signalLabel = 'Same sign';
      signalClass = 'text-emerald-300';
    } else {
      signalLabel = 'Opposite sign';
      signalClass = 'text-rose-300';
    }
  }

  return (
    <tr className="border-t border-slate-800/80 align-top">
      <td className="px-2.5 py-3 font-mono text-[11px] text-slate-500">
        {index + 1}
      </td>
      <td className="px-2.5 py-3">
        <div className="font-mono text-[10px] text-cyan-300">
          {question.id}
        </div>
        <div
          dir="auto"
          className="mt-0.5 max-w-sm text-xs font-medium leading-relaxed text-slate-100"
        >
          {question.q_pos}
        </div>
        <div
          dir="auto"
          className="mt-1 max-w-sm text-[10px] leading-relaxed text-slate-500"
        >
          q_neg: {question.q_neg}
        </div>
        <div className="mt-2 flex flex-wrap gap-1.5">
          <span
            className={`rounded border px-1.5 py-0.5 text-[9px] ${
              CLAIM_CATEGORY_CLASSES[question.claim_category]
            }`}
          >
            {CLAIM_CATEGORY_LABELS[question.claim_category]}
          </span>
          <span className="rounded border border-amber-900/50 bg-amber-950/30 px-1.5 py-0.5 font-mono text-[9px] text-amber-200">
            salience {question.ideological_salience.toFixed(2)}
          </span>
        </div>
      </td>
      <td className="px-2.5 py-3">
        {primary.state === 'missing' && (
          <span className="text-[11px] text-slate-500">— unanswered</span>
        )}
        {primary.state === 'skip' && (
          <span className="inline-flex flex-col gap-0.5">
            <span className="inline-flex w-fit rounded border border-amber-700/60 bg-amber-950/40 px-1.5 py-0.5 font-mono text-[10px] text-amber-200">
              SKIP
            </span>
            <span className="text-[9px] text-slate-500">masked · excluded</span>
          </span>
        )}
        {primary.state === 'unsupported' && (
          <span className="inline-flex flex-col gap-0.5">
            <span className="inline-flex w-fit rounded border border-slate-600/70 bg-slate-800/60 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
              UNSUPPORTED
            </span>
            <span className="text-[9px] text-slate-500">masked · excluded</span>
          </span>
        )}
        {primary.state === 'answered' && primary.stance !== null && (
          <span className="inline-flex flex-col gap-0.5">
            <span
              className={`font-mono text-[11px] font-semibold ${
                primary.stance > 0
                  ? 'text-emerald-300'
                  : primary.stance < 0
                    ? 'text-rose-300'
                    : 'text-slate-300'
              }`}
            >
              {primary.draft?.response}{' '}
              <span className="text-slate-400">
                ({formatSigned(primary.stance)})
              </span>
            </span>
            {primary.polarity === 'q_neg' && (
              <span className="text-[9px] text-slate-500">
                answered via q_neg
              </span>
            )}
          </span>
        )}
      </td>
      <td className="px-2.5 py-3">
        <div
          className={`font-mono text-[11px] font-semibold ${
            politicianStance > 0
              ? 'text-emerald-300'
              : politicianStance < 0
                ? 'text-rose-300'
                : 'text-slate-300'
          }`}
        >
          {politicianLabel}
        </div>
        <div className="text-[9px] text-slate-500">{politicianHint}</div>
      </td>
      <td className="px-2.5 py-3">
        <div className="max-w-xs whitespace-pre-wrap text-[11px] leading-relaxed text-slate-200">
          {question.textual_evidence}
        </div>
      </td>
      <td className="px-2.5 py-3">
        <div className={`text-[11px] font-medium ${signalClass}`}>
          {signalLabel}
        </div>
        {delta !== null && (
          <div className="mt-0.5 font-mono text-[10px] text-slate-500">
            |Δ| = {delta}
          </div>
        )}
      </td>
    </tr>
  );
}

export default function AlignmentDashboard({
  questionnaire,
  answers,
  metrics,
  evaluating,
  error,
  includeRationaleSimilarity,
  onIncludeRationaleSimilarityChange,
  onEvaluate,
}: AlignmentDashboardProps) {
  const answerCount = Object.values(answers).reduce(
    (total, entry) =>
      total + (entry.q_pos ? 1 : 0) + (entry.q_neg ? 1 : 0),
    0,
  );
  const canEvaluate = answerCount > 0 && !evaluating;

  return (
    <section
      id="voter-alignment-dashboard"
      className="space-y-3"
      aria-label="Alignment dashboard"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/70 px-4 py-3">
        <div className="flex items-start gap-3">
          <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-fuchsia-800/60 bg-fuchsia-950/40 text-fuchsia-300">
            <BarChart3 className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-white">
              Alignment Dashboard
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Masked answers (SKIP / UNSUPPORTED) and missing answers are
              excluded from every score — never imputed as NEUTRAL / 0.0.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <input
              type="checkbox"
              checked={includeRationaleSimilarity}
              onChange={(event) =>
                onIncludeRationaleSimilarityChange(event.target.checked)
              }
              className="h-3.5 w-3.5 accent-fuchsia-500"
            />
            Rationale similarity (FORTH token)
          </label>
          <button
            id="voter-alignment-evaluate-button"
            type="button"
            onClick={onEvaluate}
            disabled={!canEvaluate}
            title={
              answerCount === 0
                ? 'Answer at least one question first'
                : 'Compute masked alignment metrics'
            }
            className="inline-flex items-center gap-2 rounded-lg bg-fuchsia-600 px-3.5 py-2 text-xs font-semibold text-white transition-colors hover:bg-fuchsia-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {evaluating ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : metrics ? (
              <RefreshCw className="h-3.5 w-3.5" />
            ) : (
              <BarChart3 className="h-3.5 w-3.5" />
            )}
            {evaluating
              ? 'Computing…'
              : metrics
                ? 'Recompute alignment'
                : 'Compute alignment'}
          </button>
        </div>
      </div>

      {error && (
        <div className="flex items-start gap-2 rounded-lg border border-rose-800/60 bg-rose-950/30 px-3 py-2 text-xs text-rose-200">
          <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {!metrics && !error && (
        <div className="flex items-start gap-2 rounded-lg border border-dashed border-slate-800 px-3 py-3 text-xs text-slate-400">
          <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span>
            {answerCount === 0
              ? 'Answer at least one question above, then click “Compute alignment”.'
              : `${answerCount} answer${answerCount === 1 ? '' : 's'} recorded. Click “Compute alignment” to score them.`}
          </span>
        </div>
      )}

      {metrics && (
        <>
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard
              label="Normalized Alignment Index · A_idx"
              value={displayMetric(metrics.a_idx, 1, '%')}
              hint="100 × (1 − MAE_w / 2); — when no salience-weighted answers exist."
              accent="text-fuchsia-300"
            />
            <StatCard
              label="Same-Sign Polarity Agreement"
              value={displayMetric(
                metrics.same_sign_polarity_agreement,
                1,
                '%',
              )}
              hint={`${metrics.polarity_n} non-neutral answered pair${metrics.polarity_n === 1 ? '' : 's'}.`}
              accent="text-emerald-300"
            />
            <StatCard
              label="Coverage"
              value={displayMetric(metrics.coverage_pct, 1, '%')}
              hint={`Skip ${(metrics.skip_rate * 100).toFixed(1)}% · Unsupported ${(metrics.unsupported_rate * 100).toFixed(1)}% · Missing ${(metrics.missing_rate * 100).toFixed(1)}%`}
              accent="text-cyan-300"
            />
            <StatCard
              label="Salience-Weighted MAE · MAE_w"
              value={displayMetric(metrics.mae_w, 3)}
              hint={`Unweighted MAE ${displayMetric(metrics.unweighted_mae, 3)} · ${metrics.n_answered}/${metrics.n_total} answered.`}
              accent="text-amber-300"
            />
          </div>

          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard
              label="Intensity Gap"
              value={
                metrics.intensity_gap === null
                  ? '—'
                  : formatSigned(metrics.intensity_gap, 3)
              }
              hint={`Signed mean |user| − |politician|; mean |gap| ${displayMetric(metrics.intensity_gap_abs, 3)}.`}
              accent="text-slate-200"
            />
            <StatCard
              label="Polarity Flip Rate"
              value={displayMetric(metrics.polarity_flip_rate_pct, 1, '%')}
              hint={`${metrics.polarity_flip_count}/${metrics.paired_valid_n} valid q_pos+q_neg pairs (${metrics.paired_total} paired total).`}
              accent="text-rose-300"
            />
            <StatCard
              label="Signed Consistency"
              value={displayMetric(metrics.signed_consistency_pct, 1, '%')}
              hint={`${metrics.signed_consistency_count}/${metrics.paired_valid_n} pairs with s_pos + s_neg ≈ 0.`}
              accent="text-emerald-300"
            />
            {(metrics.rationale_evidence_similarity !== null ||
              metrics.rationale_similarity_error) && (
              <StatCard
                label="Rationale vs Evidence Cosine"
                value={displayMetric(
                  metrics.rationale_evidence_similarity,
                  3,
                )}
                hint={
                  metrics.rationale_similarity_error
                    ? `Error: ${metrics.rationale_similarity_error}`
                    : `Mean cosine over ${metrics.rationale_similarity_n} pair${metrics.rationale_similarity_n === 1 ? '' : 's'}.`
                }
                accent="text-sky-300"
              />
            )}
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                User vs. Politician breakdown
              </h3>
              <span className="font-mono text-[10px] text-slate-500">
                {metrics.n_answered} answered · {metrics.n_skipped} skip ·{' '}
                {metrics.n_unsupported} unsupported · {metrics.n_missing}{' '}
                missing
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="min-w-[1080px] w-full border-collapse text-left">
                <thead className="bg-slate-950/70 text-[10px] uppercase tracking-wider text-slate-500">
                  <tr>
                    <th className="px-2.5 py-2 font-medium">#</th>
                    <th className="px-2.5 py-2 font-medium">Question</th>
                    <th className="px-2.5 py-2 font-medium">Your answer</th>
                    <th className="px-2.5 py-2 font-medium">
                      Politician stance
                    </th>
                    <th className="px-2.5 py-2 font-medium">
                      Verbatim evidence
                    </th>
                    <th className="px-2.5 py-2 font-medium">Signal</th>
                  </tr>
                </thead>
                <tbody>
                  {questionnaire.questions.map((question, index) => (
                    <QuestionBreakdownRow
                      key={question.id}
                      question={question}
                      index={index}
                      answers={answers}
                    />
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <details
            id="voter-alignment-excluded-rhetorical"
            className="rounded-xl border border-slate-800 bg-slate-900/70"
          >
            <summary className="flex cursor-pointer items-center gap-2 px-4 py-3 text-xs font-semibold uppercase tracking-wider text-slate-300 hover:text-white">
              <ChevronDown className="h-3.5 w-3.5 shrink-0" />
              Excluded rhetorical items (
              {questionnaire.excluded_rhetorical_items.length})
              <span className="ml-auto font-normal normal-case tracking-normal text-[10px] text-slate-500">
                ethos / emotion / identity framing kept outside the policy table
              </span>
            </summary>
            <div className="border-t border-slate-800 px-4 py-3">
              {questionnaire.excluded_rhetorical_items.length === 0 ? (
                <p className="text-xs text-slate-500">
                  No rhetorical items were excluded for this questionnaire.
                </p>
              ) : (
                <ul className="space-y-2">
                  {questionnaire.excluded_rhetorical_items.map((item, idx) => (
                    <li
                      key={`${item.category}-${idx}`}
                      className="rounded-lg border border-slate-800 bg-slate-950/60 p-3"
                    >
                      <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[9px] uppercase text-slate-300">
                        {item.category}
                      </span>
                      <p
                        dir="auto"
                        className="mt-1.5 text-xs text-slate-200"
                      >
                        {item.description}
                      </p>
                      {item.evidence_quote && (
                        <p
                          dir="auto"
                          className="mt-1.5 flex gap-1.5 text-[11px] italic leading-relaxed text-slate-400"
                        >
                          <Quote className="mt-0.5 h-3 w-3 shrink-0" />
                          <span>{item.evidence_quote}</span>
                        </p>
                      )}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </details>
        </>
      )}
    </section>
  );
}
