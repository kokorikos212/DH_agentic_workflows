import { ListChecks, ShieldCheck } from 'lucide-react';
import type {
  AnswerMap,
  AnswerResponse,
  Polarity,
  Questionnaire,
  SpeechChunk,
} from '../api';
import QuestionnaireCard from './QuestionnaireCard';

interface QuestionnaireViewProps {
  questionnaire: Questionnaire;
  answers: AnswerMap;
  sourceChunks: SpeechChunk[];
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

export default function QuestionnaireView({
  questionnaire,
  answers,
  sourceChunks,
  onAnswer,
  onRationaleChange,
}: QuestionnaireViewProps) {
  const faithfulnessPct = Math.round(questionnaire.auditor_faithfulness * 100);

  return (
    <section
      id="voter-alignment-questionnaire"
      className="space-y-3"
      aria-label="Reverse-question questionnaire"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/70 px-4 py-3">
        <div className="flex items-start gap-3">
          <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-amber-800/60 bg-amber-950/40 text-amber-300">
            <ListChecks className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-white">
              Questionnaire · {questionnaire.questions.length} closed questions
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Neutral Reverse-Question Framing for{' '}
              <span className="font-mono text-slate-300">
                {questionnaire.speaker_id}
              </span>
              . Toggle <span className="font-mono">q_pos</span>/
              <span className="font-mono">q_neg</span> phrasing if you want to
              check polarity flip.
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-800/50 bg-emerald-950/30 px-2.5 py-1 font-mono text-[10px] text-emerald-200">
            <ShieldCheck className="h-3 w-3" />
            auditor faithfulness {faithfulnessPct}%
          </span>
        </div>
      </div>

      <div className="space-y-3">
        {questionnaire.questions.map((question, index) => (
          <QuestionnaireCard
            key={question.id}
            question={question}
            index={index}
            answers={answers}
            sourceChunks={sourceChunks}
            sourceChunkIds={questionnaire.source_chunk_ids}
            onAnswer={onAnswer}
            onRationaleChange={onRationaleChange}
          />
        ))}
      </div>
    </section>
  );
}
