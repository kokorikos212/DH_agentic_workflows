import { useCallback, useEffect, useState } from 'react';
import {
  AlertCircle,
  FileText,
  Loader2,
  ShieldCheck,
  Sparkles,
  Users,
  X,
} from 'lucide-react';
import {
  JOB_CONTEXT_STORAGE_KEY,
  JOB_ID_STORAGE_KEY,
  POLL_INTERVAL_MS,
  answersStorageKey,
  apiErrorMessage,
  buildAnswerPayload,
  evaluateAlignment,
  evaluateTemplateAnswers,
  fetchJob,
  fetchLeaders,
  generateQuestionnaire,
  isActiveJobStatus,
  type AlignmentMetrics,
  type AnswerMap,
  type AnswerResponse,
  type JobSnapshot,
  type LeaderOption,
  type Polarity,
  type SpeechChunk,
} from '../api';
import AlignmentDashboard from '../components/AlignmentDashboard';
import JobProgressBanner from '../components/JobProgressBanner';
import QuestionnaireView from '../components/QuestionnaireView';
import SpeakerSearchPanel from '../components/SpeakerSearchPanel';
import { TEMPLATE_QUESTIONNAIRE } from '../template';

interface PersistedJobContext {
  chunks?: SpeechChunk[];
  startedAt?: string;
}

function readStorage(key: string): string | null {
  if (typeof window === 'undefined') return null;
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStorage(key: string, value: string): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(key, value);
  } catch {
    /* storage can be unavailable in private mode; the page still works */
  }
}

function removeStorage(key: string): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.removeItem(key);
  } catch {
    /* ignore */
  }
}

function isMissingJobError(message: string): boolean {
  return /unknown job_id|not found|404/i.test(message);
}

function readStoredAnswers(jobId: string): AnswerMap | null {
  const raw = readStorage(answersStorageKey(jobId));
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as AnswerMap;
    return parsed && typeof parsed === 'object' ? parsed : null;
  } catch {
    return null;
  }
}

export default function VoterAlignmentPage() {
  const [leaders, setLeaders] = useState<LeaderOption[]>([]);
  const [leadersLoading, setLeadersLoading] = useState(true);
  const [leadersError, setLeadersError] = useState<string | null>(null);

  const [job, setJob] = useState<JobSnapshot | null>(null);
  const [jobChunks, setJobChunks] = useState<SpeechChunk[]>([]);
  const [resuming, setResuming] = useState<boolean>(
    () => Boolean(readStorage(JOB_ID_STORAGE_KEY)),
  );
  const [resumeDone, setResumeDone] = useState<boolean>(
    () => !readStorage(JOB_ID_STORAGE_KEY),
  );
  const [resumeError, setResumeError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [generateError, setGenerateError] = useState<string | null>(null);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);

  const [answers, setAnswers] = useState<AnswerMap>({});
  const [metrics, setMetrics] = useState<AlignmentMetrics | null>(null);
  const [evaluating, setEvaluating] = useState(false);
  const [metricsError, setMetricsError] = useState<string | null>(null);
  const [includeRationaleSimilarity, setIncludeRationaleSimilarity] =
    useState(false);

  const activeJob = isActiveJobStatus(job?.status);
  const showTemplate =
    !resuming
    && job?.questionnaire == null
    && !activeJob
    && (job === null || job.status === 'failed');
  const activeQuestionnaire =
    job?.questionnaire
    ?? (showTemplate ? TEMPLATE_QUESTIONNAIRE.questionnaire : null);
  const activeQuestionnaireId = activeQuestionnaire?.job_id ?? null;
  const activeSourceChunks = job?.questionnaire
    ? jobChunks
    : showTemplate
      ? TEMPLATE_QUESTIONNAIRE.source_chunks
      : [];

  // Load leaders + resume a previously persisted job id after reload.
  useEffect(() => {
    let cancelled = false;

    fetchLeaders()
      .then((data) => {
        if (!cancelled) setLeaders(data);
      })
      .catch((error) => {
        if (!cancelled) setLeadersError(apiErrorMessage(error));
      })
      .finally(() => {
        if (!cancelled) setLeadersLoading(false);
      });

    const savedJobId = readStorage(JOB_ID_STORAGE_KEY);
    if (!savedJobId) {
      const templateAnswers = readStoredAnswers(
        TEMPLATE_QUESTIONNAIRE.questionnaire.job_id,
      );
      if (templateAnswers) setAnswers(templateAnswers);
      setResumeDone(true);
      return () => {
        cancelled = true;
      };
    }

    setResuming(true);
    fetchJob(savedJobId)
      .then((snapshot) => {
        if (cancelled) return;
        setJob(snapshot);
        const contextRaw = readStorage(JOB_CONTEXT_STORAGE_KEY);
        if (contextRaw) {
          try {
            const context = JSON.parse(contextRaw) as PersistedJobContext;
            if (Array.isArray(context.chunks)) setJobChunks(context.chunks);
          } catch {
            /* ignore corrupt context */
          }
        }
        const restored = readStoredAnswers(savedJobId);
        if (restored) setAnswers(restored);
      })
      .catch((error) => {
        if (cancelled) return;
        const message = apiErrorMessage(error);
        if (isMissingJobError(message)) {
          removeStorage(JOB_ID_STORAGE_KEY);
          removeStorage(JOB_CONTEXT_STORAGE_KEY);
        } else {
          setResumeError(message);
        }
      })
      .finally(() => {
        if (!cancelled) {
          setResuming(false);
          setResumeDone(true);
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  // Poll active jobs every POLL_INTERVAL_MS (5–10 s) until terminal.
  useEffect(() => {
    if (!job || !isActiveJobStatus(job.status)) return;
    const jobId = job.job_id;
    let cancelled = false;
    let timer: number | undefined;

    const poll = async () => {
      try {
        const snapshot = await fetchJob(jobId);
        if (cancelled) return;
        setJob(snapshot);
        if (isActiveJobStatus(snapshot.status)) {
          timer = window.setTimeout(poll, POLL_INTERVAL_MS);
        }
      } catch (error) {
        if (cancelled) return;
        const message = apiErrorMessage(error);
        setGenerateError(message);
        if (isMissingJobError(message)) {
          removeStorage(JOB_ID_STORAGE_KEY);
          removeStorage(JOB_CONTEXT_STORAGE_KEY);
          return;
        }
        timer = window.setTimeout(poll, POLL_INTERVAL_MS);
      }
    };

    timer = window.setTimeout(poll, POLL_INTERVAL_MS);
    return () => {
      cancelled = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [job?.job_id, job?.status]);

  // Elapsed timer (ticks every second while the job is active).
  useEffect(() => {
    if (!job) {
      setElapsedSeconds(0);
      return;
    }
    const parsedStart = Date.parse(job.created_at);
    const startMs = Number.isFinite(parsedStart) ? parsedStart : Date.now();
    const compute = () => {
      let endMs = Date.now();
      if (job.status === 'completed' || job.status === 'failed') {
        const parsedEnd = Date.parse(job.updated_at);
        if (Number.isFinite(parsedEnd)) endMs = parsedEnd;
      }
      setElapsedSeconds(Math.max(0, Math.floor((endMs - startMs) / 1000)));
    };
    compute();
    if (!isActiveJobStatus(job.status)) return;
    const interval = window.setInterval(compute, 1000);
    return () => window.clearInterval(interval);
  }, [job?.job_id, job?.status, job?.created_at, job?.updated_at]);

  // Persist answers per active questionnaire (template or real job) once the
  // resume pass has settled.
  useEffect(() => {
    if (!activeQuestionnaireId || !resumeDone) return;
    writeStorage(
      answersStorageKey(activeQuestionnaireId),
      JSON.stringify(answers),
    );
  }, [answers, activeQuestionnaireId, resumeDone]);

  const handleGenerate = useCallback(
    async (chunks: SpeechChunk[]) => {
      if (!chunks.length || submitting) return;
      setSubmitting(true);
      setGenerateError(null);
      setResumeError(null);
      try {
        const response = await generateQuestionnaire(chunks);
        writeStorage(JOB_ID_STORAGE_KEY, response.job_id);
        writeStorage(
          JOB_CONTEXT_STORAGE_KEY,
          JSON.stringify({
            chunks,
            startedAt: new Date().toISOString(),
          } satisfies PersistedJobContext),
        );
        if (job?.job_id !== response.job_id) {
          removeStorage(answersStorageKey(response.job_id));
          setAnswers({});
          setMetrics(null);
          setMetricsError(null);
        }
        setJobChunks(chunks);
        try {
          const snapshot = await fetchJob(response.job_id);
          setJob(snapshot);
        } catch {
          const now = new Date().toISOString();
          setJob({
            job_id: response.job_id,
            status: response.status,
            current_stage: response.current_stage,
            chunk_hash: response.chunk_hash,
            chunk_ids: chunks.map((chunk) => chunk.chunk_id),
            speaker_id: chunks[0].speaker_id,
            created_at: now,
            updated_at: now,
            questionnaire: null,
            error: null,
          });
        }
      } catch (error) {
        setGenerateError(apiErrorMessage(error));
      } finally {
        setSubmitting(false);
      }
    },
    [job?.job_id, submitting],
  );

  const handleAnswer = useCallback(
    (
      questionId: string,
      polarity: Polarity,
      response: AnswerResponse,
    ) => {
      setAnswers((previous) => {
        const entry = previous[questionId] ?? {};
        const existing = entry[polarity];
        return {
          ...previous,
          [questionId]: {
            ...entry,
            [polarity]: {
              response,
              rationale: existing?.rationale ?? '',
            },
          },
        };
      });
      setMetrics(null);
      setMetricsError(null);
    },
    [],
  );

  const handleRationaleChange = useCallback(
    (questionId: string, polarity: Polarity, rationale: string) => {
      setAnswers((previous) => {
        const entry = previous[questionId];
        const existing = entry?.[polarity];
        if (!entry || !existing) return previous;
        return {
          ...previous,
          [questionId]: {
            ...entry,
            [polarity]: { ...existing, rationale },
          },
        };
      });
    },
    [],
  );

  const handleEvaluate = useCallback(async () => {
    if (!activeQuestionnaire || !activeQuestionnaireId) return;
    setEvaluating(true);
    setMetricsError(null);
    try {
      const payload = buildAnswerPayload(answers);
      const computed = job?.questionnaire
        ? await evaluateAlignment(
            job.job_id,
            payload,
            0.25,
            includeRationaleSimilarity,
          )
        : await evaluateTemplateAnswers(
            payload,
            0.25,
            includeRationaleSimilarity,
          );
      setMetrics(computed);
    } catch (error) {
      setMetricsError(apiErrorMessage(error));
    } finally {
      setEvaluating(false);
    }
  }, [
    activeQuestionnaire,
    activeQuestionnaireId,
    job?.job_id,
    job?.questionnaire,
    answers,
    includeRationaleSimilarity,
  ]);

  return (
    <div id="screen-5-container" className="space-y-4 pb-28 animate-fadeIn">
      <section className="rounded-xl border border-slate-800 bg-gradient-to-r from-slate-900 via-slate-900 to-cyan-950/40 p-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 flex h-10 w-10 shrink-0 items-center justify-center rounded-lg border border-cyan-700/60 bg-cyan-950/50 text-cyan-300">
              <Users className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-white">
                Voter Alignment
              </h1>
              <p className="mt-1 max-w-3xl text-xs leading-relaxed text-slate-400">
                Search the Greek Parliament RAG corpus for a politician&apos;s
                statements, select speech chunk(s), run the 6-role Plurals
                Reverse-Question Framing pipeline to generate a neutral closed
                questionnaire, answer it, and compare your stances with the
                coded politician positions.
              </p>
            </div>
          </div>
          <div className="flex flex-wrap gap-1.5">
            <span className="inline-flex items-center gap-1 rounded-full border border-cyan-800/60 bg-cyan-950/30 px-2.5 py-1 font-mono text-[10px] text-cyan-200">
              <ShieldCheck className="h-3 w-3" />
              masked SKIP / UNSUPPORTED
            </span>
            <span className="inline-flex items-center gap-1 rounded-full border border-fuchsia-800/60 bg-fuchsia-950/30 px-2.5 py-1 font-mono text-[10px] text-fuchsia-200">
              <Sparkles className="h-3 w-3" />
              Plurals 6-role
            </span>
          </div>
        </div>
      </section>

      {resumeError && (
        <div className="flex items-start gap-2 rounded-lg border border-amber-800/60 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
          <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span className="flex-1">
            Could not resume the saved questionnaire job: {resumeError}
          </span>
          <button
            type="button"
            onClick={() => setResumeError(null)}
            aria-label="Dismiss resume error"
            className="rounded p-0.5 hover:bg-amber-900/40"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      <SpeakerSearchPanel
        leaders={leaders}
        leadersLoading={leadersLoading}
        leadersError={leadersError}
        generating={submitting}
        generateBlocked={activeJob}
        onGenerate={handleGenerate}
      />

      {generateError && (
        <div className="flex items-start gap-2 rounded-lg border border-rose-800/60 bg-rose-950/30 px-3 py-2 text-xs text-rose-200">
          <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span className="flex-1 break-words">{generateError}</span>
          <button
            type="button"
            onClick={() => setGenerateError(null)}
            aria-label="Dismiss job error"
            className="rounded p-0.5 hover:bg-rose-900/40"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {resuming && !job && (
        <div className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/70 px-4 py-4 text-xs text-slate-400">
          <Loader2 className="h-4 w-4 animate-spin text-cyan-300" />
          Resuming saved questionnaire job…
        </div>
      )}

      {job && <JobProgressBanner job={job} elapsedSeconds={elapsedSeconds} />}

      {showTemplate && (
        <section
          id="voter-alignment-template-banner"
          className="flex flex-wrap items-start justify-between gap-3 rounded-xl border border-cyan-800/50 bg-cyan-950/20 px-4 py-3"
        >
          <div className="flex items-start gap-3">
            <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-cyan-800/60 bg-cyan-950/50 text-cyan-300">
              <FileText className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-white">
                Template questionnaire — preloaded
              </h2>
              <p className="mt-0.5 max-w-3xl text-xs leading-relaxed text-slate-400">
                {TEMPLATE_QUESTIONNAIRE.questionnaire.questions.length} sample
                closed questions
                {TEMPLATE_QUESTIONNAIRE.source_chunks[0]?.speaker_name
                  ? ` · ${TEMPLATE_QUESTIONNAIRE.source_chunks[0].speaker_name}`
                  : ''}
                {TEMPLATE_QUESTIONNAIRE.source_chunks[0]?.date
                  ? ` · ${TEMPLATE_QUESTIONNAIRE.source_chunks[0].date}`
                  : ''}
                . Answer below to try the questionnaire cards and alignment
                dashboard immediately, or search a speech chunk above to
                generate a real questionnaire (which replaces this template).
              </p>
            </div>
          </div>
          <span className="rounded-full border border-cyan-800/60 bg-cyan-950/40 px-2.5 py-1 font-mono text-[10px] uppercase tracking-wider text-cyan-200">
            template · {TEMPLATE_QUESTIONNAIRE.questionnaire.job_id}
          </span>
        </section>
      )}

      {activeQuestionnaire && (
        <>
          <QuestionnaireView
            questionnaire={activeQuestionnaire}
            answers={answers}
            sourceChunks={activeSourceChunks}
            onAnswer={handleAnswer}
            onRationaleChange={handleRationaleChange}
          />
          <AlignmentDashboard
            questionnaire={activeQuestionnaire}
            answers={answers}
            metrics={metrics}
            evaluating={evaluating}
            error={metricsError}
            includeRationaleSimilarity={includeRationaleSimilarity}
            onIncludeRationaleSimilarityChange={setIncludeRationaleSimilarity}
            onEvaluate={handleEvaluate}
          />
        </>
      )}
    </div>
  );
}
