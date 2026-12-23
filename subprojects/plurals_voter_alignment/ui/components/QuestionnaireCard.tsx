import { useState } from 'react';
import {
  BookOpen,
  Check,
  ChevronDown,
  Info,
  Quote,
} from 'lucide-react';
import {
  CLAIM_CATEGORY_CLASSES,
  CLAIM_CATEGORY_LABELS,
  formatSigned,
  stanceFromResponse,
  type AnswerMap,
  type AnswerResponse,
  type Polarity,
  type ReverseQuestion,
  type SpeechChunk,
} from '../api';

interface QuestionnaireCardProps {
  question: ReverseQuestion;
  index: number;
  answers: AnswerMap;
  sourceChunks: SpeechChunk[];
  sourceChunkIds: string[];
  onAnswer: (
    questionId: string,
    polarity: Polarity,
    response: AnswerResponse,
  ) => void;
  onRationaleChange: (
    questionId: string,
    polarity: Polarity,
    rationale: string,
  ) => void;
}

interface ResponseOption {
  value: AnswerResponse;
  label: string;
  hint: string;
  activeClass: string;
}

const RESPONSE_OPTIONS: ResponseOption[] = [
  {
    value: 'YES',
    label: 'YES',
    hint: 'Affirms the phrasing (+1)',
    activeClass:
      'border-emerald-400/70 bg-emerald-600/80 text-white shadow-emerald-900/50',
  },
  {
    value: 'NO',
    label: 'NO',
    hint: 'Rejects the phrasing (−1)',
    activeClass:
      'border-rose-400/70 bg-rose-600/80 text-white shadow-rose-900/50',
  },
  {
    value: 'NEUTRAL',
    label: 'NEUTRAL',
    hint: 'Neither — scored 0.0 in metrics',
    activeClass:
      'border-slate-400/70 bg-slate-600/80 text-white shadow-slate-900/50',
  },
  {
    value: 'SKIP',
    label: 'SKIP',
    hint: 'Masked — excluded from all metrics, never treated as neutral',
    activeClass:
      'border-amber-400/70 bg-amber-600/80 text-slate-950 shadow-amber-900/50',
  },
  {
    value: 'UNSUPPORTED',
    label: 'UNSUPPORTED',
    hint: 'Masked — not enough context; excluded from all metrics',
    activeClass:
      'border-slate-400/70 bg-slate-500/70 text-white shadow-slate-900/50',
  },
];

export default function QuestionnaireCard({
  question,
  index,
  answers,
  sourceChunks,
  sourceChunkIds,
  onAnswer,
  onRationaleChange,
}: QuestionnaireCardProps) {
  const [polarity, setPolarity] = useState<Polarity>('q_pos');
  const entry = answers[question.id] ?? {};
  const activeDraft = entry[polarity];
  const otherPolarity: Polarity = polarity === 'q_pos' ? 'q_neg' : 'q_pos';
  const otherDraft = entry[otherPolarity];
  const questionText =
    polarity === 'q_pos' ? question.q_pos : question.q_neg;
  const activeStance = activeDraft
    ? stanceFromResponse(activeDraft.response)
    : null;
  const stanceQPos =
    activeStance === null
      ? null
      : polarity === 'q_neg'
        ? -activeStance
        : activeStance;
  const saliencePct = Math.round(question.ideological_salience * 100);

  return (
    <article
      id={`question-card-${question.id}`}
      className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg shadow-slate-950/20"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded-md border border-slate-700 bg-slate-950 px-2 py-0.5 font-mono text-[11px] font-semibold text-cyan-300">
            {question.id || `Q${index + 1}`}
          </span>
          <span
            className={`rounded-md border px-2 py-0.5 text-[10px] font-medium ${
              CLAIM_CATEGORY_CLASSES[question.claim_category]
            }`}
          >
            {CLAIM_CATEGORY_LABELS[question.claim_category] ??
              question.claim_category}
          </span>
          <span
            className="inline-flex items-center gap-1.5 rounded-md border border-amber-900/50 bg-amber-950/30 px-2 py-0.5 text-[10px] text-amber-200"
            title="Ideological salience weights the stance error in MAE_w"
          >
            Salience {question.ideological_salience.toFixed(2)}
            <span className="inline-block h-1.5 w-10 overflow-hidden rounded-full bg-slate-800">
              <span
                className="block h-full rounded-full bg-amber-400"
                style={{ width: `${saliencePct}%` }}
              />
            </span>
          </span>
        </div>

        <div
          className="inline-flex rounded-lg border border-slate-800 bg-slate-950 p-0.5"
          role="group"
          aria-label="Question phrasing"
        >
          <button
            type="button"
            onClick={() => setPolarity('q_pos')}
            aria-pressed={polarity === 'q_pos'}
            className={`rounded-md px-2 py-1 font-mono text-[10px] transition-colors ${
              polarity === 'q_pos'
                ? 'bg-cyan-600/80 text-white'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            q_pos · positive
          </button>
          <button
            type="button"
            onClick={() => setPolarity('q_neg')}
            aria-pressed={polarity === 'q_neg'}
            className={`rounded-md px-2 py-1 font-mono text-[10px] transition-colors ${
              polarity === 'q_neg'
                ? 'bg-fuchsia-600/80 text-white'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            q_neg · negated
          </button>
        </div>
      </div>

      <p
        dir="auto"
        className="mt-3 text-base leading-relaxed font-medium text-slate-50"
      >
        {questionText}
      </p>

      {otherDraft && (
        <p className="mt-1.5 text-[11px] text-slate-500">
          Paired {otherPolarity} answer recorded:{' '}
          <span className="font-mono text-slate-300">
            {otherDraft.response}
          </span>{' '}
          (optional polarity-flip check).
        </p>
      )}

      <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-5">
        {RESPONSE_OPTIONS.map((option) => {
          const selected = activeDraft?.response === option.value;
          return (
            <button
              key={option.value}
              type="button"
              title={option.hint}
              aria-pressed={selected}
              onClick={() => onAnswer(question.id, polarity, option.value)}
              className={`flex items-center justify-center gap-1.5 rounded-lg border px-2 py-2 text-[11px] font-semibold transition-all ${
                selected
                  ? `${option.activeClass} shadow-sm`
                  : 'border-slate-700 bg-slate-950/60 text-slate-300 hover:border-slate-500 hover:text-white'
              }`}
            >
              {selected && <Check className="h-3 w-3 shrink-0" />}
              {option.label}
            </button>
          );
        })}
      </div>

      <div className="mt-2 flex flex-wrap items-start gap-x-4 gap-y-1 text-[10px] text-slate-500">
        <span className="inline-flex items-center gap-1">
          <Info className="h-3 w-3 shrink-0" />
          NEUTRAL is scored <span className="font-mono text-slate-300">0.0</span>.
        </span>
        <span>
          <span className="font-mono text-amber-300">SKIP</span> and{' '}
          <span className="font-mono text-slate-300">UNSUPPORTED</span> are
          masked and excluded from every metric — never treated as neutral.
        </span>
        {activeDraft && activeStance !== null && (
          <span className="font-mono text-cyan-300">
            coded in q_pos space: {formatSigned(stanceQPos ?? 0)}
          </span>
        )}
      </div>

      {activeDraft && (
        <label className="mt-3 block">
          <span className="mb-1 block text-[10px] font-medium uppercase tracking-wider text-slate-500">
            Rationale (optional · used for rationale-vs-evidence similarity)
          </span>
          <input
            type="text"
            value={activeDraft.rationale}
            onChange={(event) =>
              onRationaleChange(question.id, polarity, event.target.value)
            }
            placeholder="Γιατί απαντάς έτσι; (προαιρετικό)"
            className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 placeholder:text-slate-600"
          />
        </label>
      )}

      <details className="mt-3 rounded-lg border border-slate-800 bg-slate-950/50">
        <summary className="flex cursor-pointer items-center gap-1.5 px-3 py-2 text-[11px] text-slate-400 hover:text-slate-200">
          <ChevronDown className="h-3.5 w-3.5 shrink-0" />
          <BookOpen className="h-3.5 w-3.5 shrink-0" />
          See source context
        </summary>
        <div className="space-y-3 border-t border-slate-800 px-3 py-3">
          <div>
            <span className="mb-1 block text-[10px] font-semibold uppercase tracking-wider text-slate-500">
              Verbatim textual evidence
            </span>
            <blockquote className="flex gap-2 rounded-md border border-slate-800 bg-slate-900/60 p-2.5 text-xs leading-relaxed text-slate-200">
              <Quote className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-500" />
              <span dir="auto" className="whitespace-pre-wrap">
                {question.textual_evidence}
              </span>
            </blockquote>
          </div>

          <div>
            <span className="mb-1 block text-[10px] font-semibold uppercase tracking-wider text-slate-500">
              Retrieved speech chunk{sourceChunks.length === 1 ? '' : 's'}
            </span>
            {sourceChunks.length > 0 ? (
              <div className="space-y-2">
                {sourceChunks.map((chunk) => (
                  <div
                    key={chunk.chunk_id}
                    className="rounded-md border border-slate-800 bg-slate-900/50 p-2.5"
                  >
                    <div className="mb-1 flex flex-wrap items-center gap-2 font-mono text-[10px] text-slate-500">
                      <span className="text-slate-300">{chunk.chunk_id}</span>
                      {chunk.date && <span>{chunk.date}</span>}
                      {chunk.topic && <span>{chunk.topic}</span>}
                      <span>{chunk.speaker_name || chunk.speaker_id}</span>
                    </div>
                    <p
                      dir="auto"
                      className="text-xs leading-relaxed text-slate-300 whitespace-pre-wrap"
                    >
                      {chunk.text}
                    </p>
                  </div>
                ))}
              </div>
            ) : (
              <p className="font-mono text-[10px] text-slate-500">
                source_chunk_ids: {sourceChunkIds.join(', ') || '—'}
              </p>
            )}
          </div>
        </div>
      </details>
    </article>
  );
}
