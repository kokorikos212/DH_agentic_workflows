/** API client, shared types and small helpers for the Voter Alignment UI.
 *
 * The page lives inside `subprojects/plurals_voter_alignment/ui/`; it reuses
 * only the Studio's `apiFetch` helper (base URL, session bearer token and
 * timeout policy) and talks exclusively to `/api/v1/voter-alignment/*`.
 */
import { apiFetch } from '../../../frontend/src/apiConfig';

export const API_PREFIX = '/api/v1/voter-alignment';
export const POLL_INTERVAL_MS = 6000;
export const JOB_ID_STORAGE_KEY = 'talos.plurals_voter_alignment.job_id';
export const JOB_CONTEXT_STORAGE_KEY = 'talos.plurals_voter_alignment.job_context';

export const answersStorageKey = (jobId: string) =>
  `talos.plurals_voter_alignment.answers.${jobId}`;

export const STAGE_ORDER = [
  'reframer_a',
  'reframer_b',
  'question_architect',
  'stance_coder',
  'reconstructor',
  'big_picture_auditor',
] as const;
export type PluralsStage = (typeof STAGE_ORDER)[number];

export const STAGE_LABELS: Record<string, string> = {
  starting: 'Starting',
  reframer_a: 'Reframer A — policy claims',
  reframer_b: 'Reframer B — pragmatics',
  question_architect: 'Question Architect — q_pos / q_neg',
  stance_coder: 'Stance Coder',
  reconstructor: 'Reconstructor',
  big_picture_auditor: 'Big-Picture Auditor',
  completed: 'Completed',
  failed: 'Failed',
};

export type JobStatus = 'pending' | 'running' | 'completed' | 'failed';
export type AnswerResponse = 'YES' | 'NO' | 'NEUTRAL' | 'SKIP' | 'UNSUPPORTED';
export type Polarity = 'q_pos' | 'q_neg';
export type ClaimCategory =
  | 'ideological_policy'
  | 'factual_institutional'
  | 'biographical_demographic';

export const CLAIM_CATEGORY_LABELS: Record<ClaimCategory, string> = {
  ideological_policy: 'Ideological / Policy',
  factual_institutional: 'Factual / Institutional',
  biographical_demographic: 'Biographical / Demographic',
};

export const CLAIM_CATEGORY_CLASSES: Record<ClaimCategory, string> = {
  ideological_policy: 'border-fuchsia-700/60 bg-fuchsia-950/40 text-fuchsia-200',
  factual_institutional: 'border-sky-700/60 bg-sky-950/40 text-sky-200',
  biographical_demographic: 'border-slate-600/70 bg-slate-800/60 text-slate-200',
};

export interface LeaderOption {
  key: string;
  display_name: string;
  display_name_en: string;
  party: string;
  agent_id: string;
  speaker_ids: string[];
}

export interface SpeechChunk {
  chunk_id: string;
  speaker_id: string;
  speaker_name: string;
  text: string;
  session_id: string;
  date: string;
  topic: string;
  score: number;
}

export interface ReverseQuestion {
  id: string;
  q_pos: string;
  q_neg: string;
  politician_stance: number;
  ideological_salience: number;
  claim_category: ClaimCategory;
  textual_evidence: string;
}

export interface ExcludedRhetoricalItem {
  category: string;
  description: string;
  evidence_quote: string;
}

export interface Questionnaire {
  job_id: string;
  source_chunk_ids: string[];
  speaker_id: string;
  questions: ReverseQuestion[];
  excluded_rhetorical_items: ExcludedRhetoricalItem[];
  auditor_faithfulness: number;
  created_at: string;
}

export interface UserAnswerPayload {
  question_id: string;
  polarity: Polarity;
  response: AnswerResponse;
  rationale?: string;
}

export interface AlignmentMetrics {
  n_total: number;
  n_answered: number;
  n_skipped: number;
  n_unsupported: number;
  n_missing: number;
  coverage: number;
  coverage_pct: number;
  skip_rate: number;
  unsupported_rate: number;
  missing_rate: number;
  masked_rate: number;
  same_sign_polarity_agreement: number | null;
  polarity_n: number;
  mae_w: number | null;
  unweighted_mae: number | null;
  a_idx: number | null;
  intensity_gap: number | null;
  intensity_gap_abs: number | null;
  paired_total: number;
  paired_valid_n: number;
  polarity_flip_count: number;
  signed_consistency_count: number;
  polarity_flip_rate_pct: number | null;
  signed_consistency_pct: number | null;
  rationale_evidence_similarity: number | null;
  rationale_similarity_n: number;
  rationale_similarity_error: string | null;
}

export interface StageOutput {
  stage: string;
  output: unknown;
  completed_at: string;
  duration_ms?: number | null;
}

export interface JobSnapshot {
  job_id: string;
  status: JobStatus;
  current_stage: string | null;
  chunk_hash: string;
  chunk_ids: string[];
  speaker_id: string;
  created_at: string;
  updated_at: string;
  stage_outputs?: StageOutput[];
  questionnaire: Questionnaire | null;
  error: string | null;
}

export interface GenerateResponse {
  job_id: string;
  status: JobStatus;
  current_stage: string | null;
  chunk_hash: string;
  deduplicated: boolean;
}

export interface SearchRequest {
  speaker_id: string;
  query?: string;
  topic?: string;
  keyword?: string;
  top_k?: number;
}

interface SearchResponseBody {
  chunks: SpeechChunk[];
  count: number;
}

interface LeadersResponseBody {
  leaders: LeaderOption[];
}

export interface AnswerDraft {
  response: AnswerResponse;
  rationale: string;
}

export type PolarityAnswers = Partial<Record<Polarity, AnswerDraft>>;
export type AnswerMap = Record<string, PolarityAnswers>;

export interface PrimaryAnswer {
  polarity: Polarity | null;
  draft: AnswerDraft | null;
  state: 'answered' | 'skip' | 'unsupported' | 'missing';
  /** User stance mapped into the q_pos proposition space, or null when masked/missing. */
  stance: number | null;
}

export function apiErrorMessage(error: unknown): string {
  if (error instanceof Error) return error.message || error.name;
  if (typeof error === 'string') return error;
  return 'Unexpected error';
}

function describeDetail(detail: unknown): string {
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (item && typeof item === 'object' && 'msg' in item) {
          const record = item as { loc?: unknown; msg?: unknown };
          const location = Array.isArray(record.loc)
            ? record.loc.filter((part) => part !== 'body').join('.')
            : '';
          return `${location ? `${location}: ` : ''}${String(record.msg)}`;
        }
        try {
          return JSON.stringify(item);
        } catch {
          return String(item);
        }
      })
      .join('; ');
  }
  if (detail == null) return '';
  try {
    return JSON.stringify(detail);
  } catch {
    return String(detail);
  }
}

async function request<T>(
  path: string,
  init: RequestInit = {},
  timeoutMs = 120_000,
): Promise<T> {
  const headers = new Headers(init.headers ?? undefined);
  if (!headers.has('Content-Type') && init.body !== undefined) {
    headers.set('Content-Type', 'application/json');
  }
  const response = await apiFetch(`${API_PREFIX}${path}`, {
    ...init,
    headers,
    timeoutMs,
  });
  const text = await response.text();
  let payload: unknown = null;
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = text;
    }
  }
  if (!response.ok) {
    let detail = '';
    if (payload && typeof payload === 'object' && 'detail' in payload) {
      detail = describeDetail((payload as { detail: unknown }).detail);
    } else if (typeof payload === 'string') {
      detail = payload;
    }
    throw new Error(detail || `Request failed with HTTP ${response.status}`);
  }
  return payload as T;
}

export async function fetchLeaders(): Promise<LeaderOption[]> {
  const data = await request<LeadersResponseBody>('/leaders');
  return data.leaders;
}

export async function searchChunks(
  searchRequest: SearchRequest,
): Promise<SpeechChunk[]> {
  const data = await request<SearchResponseBody>(
    '/search',
    { method: 'POST', body: JSON.stringify(searchRequest) },
    300_000,
  );
  return data.chunks;
}

export async function generateQuestionnaire(
  chunks: SpeechChunk[],
): Promise<GenerateResponse> {
  return request<GenerateResponse>('/generate', {
    method: 'POST',
    body: JSON.stringify({ chunks }),
  });
}

export async function fetchJob(jobId: string): Promise<JobSnapshot> {
  return request<JobSnapshot>(`/jobs/${encodeURIComponent(jobId)}`);
}

export async function evaluateAlignment(
  jobId: string,
  answers: UserAnswerPayload[],
  polarityTolerance = 0.25,
  includeRationaleSimilarity = false,
): Promise<AlignmentMetrics> {
  return request<AlignmentMetrics>(
    '/evaluate',
    {
      method: 'POST',
      body: JSON.stringify({
        job_id: jobId,
        answers,
        polarity_tolerance: polarityTolerance,
        include_rationale_similarity: includeRationaleSimilarity,
      }),
    },
    180_000,
  );
}

export async function evaluateTemplateAnswers(
  answers: UserAnswerPayload[],
  polarityTolerance = 0.25,
  includeRationaleSimilarity = false,
): Promise<AlignmentMetrics> {
  return request<AlignmentMetrics>(
    '/template/evaluate',
    {
      method: 'POST',
      body: JSON.stringify({
        answers,
        polarity_tolerance: polarityTolerance,
        include_rationale_similarity: includeRationaleSimilarity,
      }),
    },
    180_000,
  );
}

export function isActiveJobStatus(status: JobStatus | null | undefined): boolean {
  return status === 'pending' || status === 'running';
}

export function stanceFromResponse(response: AnswerResponse): number | null {
  switch (response) {
    case 'YES':
      return 1;
    case 'NO':
      return -1;
    case 'NEUTRAL':
      return 0;
    default:
      return null;
  }
}

/** Mirrors the backend `_primary_answer` rule: q_pos wins when present, even
 *  when it is masked; a q_neg-only answer is negated into q_pos space. */
export function primaryAnswer(
  questionId: string,
  answers: AnswerMap,
): PrimaryAnswer {
  const entry = answers[questionId] ?? {};
  const interpret = (draft: AnswerDraft, polarity: Polarity): PrimaryAnswer => {
    const raw = stanceFromResponse(draft.response);
    if (raw === null) {
      return {
        polarity,
        draft,
        state: draft.response === 'SKIP' ? 'skip' : 'unsupported',
        stance: null,
      };
    }
    return {
      polarity,
      draft,
      state: 'answered',
      stance: polarity === 'q_neg' ? -raw : raw,
    };
  };
  if (entry.q_pos) return interpret(entry.q_pos, 'q_pos');
  if (entry.q_neg) return interpret(entry.q_neg, 'q_neg');
  return { polarity: null, draft: null, state: 'missing', stance: null };
}

export function buildAnswerPayload(answers: AnswerMap): UserAnswerPayload[] {
  const payload: UserAnswerPayload[] = [];
  for (const [questionId, entry] of Object.entries(answers)) {
    for (const polarity of ['q_pos', 'q_neg'] as const) {
      const draft = entry[polarity];
      if (!draft) continue;
      payload.push({
        question_id: questionId,
        polarity,
        response: draft.response,
        rationale: draft.rationale.trim(),
      });
    }
  }
  return payload;
}

export function formatSigned(value: number, digits = 2): string {
  return `${value >= 0 ? '+' : ''}${value.toFixed(digits)}`;
}

export function formatDuration(totalSeconds: number): string {
  const safe = Math.max(0, Math.floor(totalSeconds));
  const hours = Math.floor(safe / 3600);
  const minutes = Math.floor((safe % 3600) / 60);
  const seconds = safe % 60;
  const mmss = `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
  return hours > 0 ? `${String(hours).padStart(2, '0')}:${mmss}` : mmss;
}
