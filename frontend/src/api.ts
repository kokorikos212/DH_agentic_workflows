// src/api.ts — typed client for the Talos FastAPI backend (/api/*).
// Mirrors the shapes of the interfaces declared in App.tsx.

export interface GraphNodeData {
  id: string;
  label: string;
  type: 'ibis:Issue' | 'ibis:Position' | 'schema:Person' | 'schema:Organization'
    | 'prov:Activity' | 'skos:Concept';
  speaker?: string;
  claimText?: string;
  timestamp?: string;
  weight?: number;
}

export interface GraphEdgeData {
  source: string;
  target: string;
  label: string;
  type: 'ibis:rebuts' | 'ibis:respondsTo' | 'ibis:asserts' | 'schema:about'
    | 'aif:conflicts' | 'schema:isBasedOn' | 'ibis:endorses' | 'aif:supports';
}

/** The three discourse shapes the backend can detect before synthesis. */
export type DiscourseGenre = 'resolution' | 'deliberation' | 'statement';

export interface TriageResponse {
  ok: boolean;
  genre: DiscourseGenre;
  error?: string;
}

export interface HealthReport {
  connectivity_ratio?: number | string;
  fragmentation_index?: number | string;
  siloed_components?: number | string;
  procedural_equality?: number | string;
  is_healthy?: boolean;
  health_verdict?: string;
  error?: string;
}

export interface SynthesizeResponse {
  ok: boolean;
  ttl: string;
  html?: string;
  note: string;
  /** The genre the backend actually synthesized with. */
  genre?: DiscourseGenre;
  nodes: GraphNodeData[];
  edges: GraphEdgeData[];
  health: HealthReport;
}

export interface SparqlResponse {
  ok: boolean;
  columns?: string[];
  rows?: (string | number)[][];
  error?: string;
}

export interface IngestStage {
  stage: string;
  ok: boolean;
  seconds: number;
  detail?: string;
}

export interface IngestResponse {
  ok: boolean;
  text?: string;
  error?: string;
  message?: string;
  file_path?: string;
  /**
   * `"playlist"` marks a download-only harvest: the tracks were saved under a
   * folder named after the playlist and no transcript was produced, so
   * `files`/`directory` carry the result instead of `text`.
   *
   * `"download"` is the single-video download-only result: the audio is on
   * disk and `audio_rel_path` addresses it, but no ASR ran — the Audio
   * Speech panel transcribes it on the user's click.
   */
  kind?: 'playlist' | 'download';
  /** Absolute paths of every file a playlist harvest downloaded. */
  files?: string[];
  /** Folder a playlist harvest wrote into (`input/audio/<playlist title>/`). */
  directory?: string;
  playlist_title?: string;
  /** Sandbox-relative path of the transcript Markdown written by this run. */
  rel_path?: string;
  /** Sandbox-relative path of the audio a stream harvest downloaded.
   *  Distinct from `rel_path`, which is the transcript document. */
  audio_rel_path?: string;
  audio_name?: string;
  audio_size?: number;
  ttl?: string;
  nodes?: GraphNodeData[];
  edges?: GraphEdgeData[];
  note?: string;
  db_registered?: boolean;
  video_id?: string;
  health?: HealthReport;
  stages?: IngestStage[];
}

export interface ReadFileResponse {
  ok: boolean;
  content?: string;
  rel_path?: string;
  error?: string;
}

/** Result of persisting the canvas Turtle into the user's graphs folder.
 *  `rel_path` is sandbox-relative (`graphs/<file>.ttl`), never a host path. */
export interface SaveGraphResponse {
  ok: boolean;
  rel_path?: string;
  bytes?: number;
  error?: string;
}

export interface AuthResponse {
  ok: boolean;
  message: string;
  projects?: string[];
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new Error(`API ${res.status} on ${path}`);
  }
  return res.json() as Promise<T>;
}

export interface AgentToolCallResult {
  tool: string;
  details: string;
  status: 'done' | 'error';
  /** Full SPARQL text when the call was a graph query (details is truncated). */
  query?: string;
}

/** What the user is looking at, sent beside the message so the agent's
 *  corpus/graph tools can read it without the model passing it as an argument. */
export interface AgentRequestContext {
  corpus?: string;
  ttl?: string;
}

export interface AgentResponse {
  ok: boolean;
  reply?: string;
  error?: string;
  tool_calls?: AgentToolCallResult[];
}

export interface ChannelIngestResponse {
  ok: boolean;
  error?: string;
  channel_id?: string;
  channel_title?: string;
  videos_registered?: number;
  videos?: Array<{ id: string; title: string }>;
  processed?: ProcessedVideo[];
  job_id?: string;
}

/** One channel video that made it all the way through ASR.
 *
 * `rel_path` is the sandbox handle for the transcript it produced, and is
 * absent when ASR returned empty text (nothing was written to disk). */
export interface ProcessedVideo {
  id: string;
  title: string;
  transcript_chars: number;
  rel_path?: string;
}

export interface ChannelJobResult {
  channel_id: string;
  channel_title: string;
  videos_registered: number;
  videos: Array<{ id: string; title: string }>;
  processed_count: number;
  processed: ProcessedVideo[];
}

export interface JobSnapshot {
  id: string;
  kind: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  progress: number;
  stage: string;
  detail: string;
  logs: string[];
  result?: ChannelJobResult | null;
  error?: string | null;
  started_at?: number | null;
  finished_at?: number | null;
}

export interface JobStatusResponse {
  ok: boolean;
  error?: string;
  job?: JobSnapshot;
}

export const api = {
  synthesize: (text: string, userId: string, projectId: string,
               genre?: DiscourseGenre) =>
    post<SynthesizeResponse>('/api/synthesize_graph', {
      text,
      user_id: userId,
      project_id: projectId,
      // Omit the key entirely in auto mode: the backend detects the genre
      // from the corpus it actually receives.
      ...(genre ? { genre } : {}),
    }),

  triage: (text: string) =>
    post<TriageResponse>('/api/triage', { text }),

  /** Persist the reviewed Turtle graph in the user's sandbox `graphs/`. */
  saveGraph: (userId: string, projectId: string, ttl: string) =>
    post<SaveGraphResponse>('/api/graphs/save', {
      user_id: userId,
      project_id: projectId,
      ttl,
    }),

  sparql: (ttl: string, query: string) =>
    post<SparqlResponse>('/api/sparql', { ttl, query }),

  ingestStream: (
    url: string,
    format: string,
    language: string,
    userId: string,
    projectId: string,
    transcribe = true
  ) =>
    post<IngestResponse>('/api/ingest', {
      mode: 'stream',
      url,
      format,
      language,
      user_id: userId,
      project_id: projectId,
      // false stops after the download: the Audio Speech panel owns the
      // transcription click.
      transcribe,
    }),

  /** Transcribe a file the harvest already put in the project sandbox. */
  transcribeSandbox: (
    relPath: string,
    language: string,
    userId: string,
    projectId: string
  ) =>
    post<IngestResponse>('/api/ingest', {
      mode: 'transcribe',
      rel_path: relPath,
      language,
      user_id: userId,
      project_id: projectId,
    }),

  ingestChannel: (
    channel: string,
    userId: string,
    projectId: string,
    process: boolean,
    limit: number | null
  ) =>
    post<ChannelIngestResponse>('/api/ingest/channel', {
      channel,
      user_id: userId,
      project_id: projectId,
      process,
      limit,
      background: true,
    }),

  jobStatus: async (jobId: string): Promise<JobStatusResponse> => {
    const res = await fetch(`/api/jobs/${jobId}`);
    return res.json() as Promise<JobStatusResponse>;
  },

  ingestUpload: async (
    file: File,
    mode: 'audio' | 'scan' | 'text' | 'ttl',
    opts: { language?: string; ocrMode?: string; userId: string; projectId: string }
  ): Promise<IngestResponse> => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('mode', mode);
    fd.append('language', opts.language ?? 'Auto-Detect');
    fd.append('ocr_mode', opts.ocrMode ?? 'Original');
    fd.append('user_id', opts.userId);
    fd.append('project_id', opts.projectId);
    const res = await fetch('/api/ingest/upload', { method: 'POST', body: fd });
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/ingest/upload`);
    }
    return res.json() as Promise<IngestResponse>;
  },

  login: (username: string, password: string) =>
    post<AuthResponse>('/api/auth', { action: 'login', username, password }),

  register: (username: string, password: string) =>
    post<AuthResponse>('/api/auth', { action: 'register', username, password }),

  projects: (userId: string) =>
    post<{ ok: boolean; projects: string[] }>('/api/projects', {
      user_id: userId,
      action: 'list',
    }),

  createProject: (userId: string, projectName: string) =>
    post<{ ok: boolean; message: string; projects: string[] }>('/api/projects', {
      user_id: userId,
      action: 'create',
      project_name: projectName,
    }),

  files: async (userId: string, projectId: string, relPath = '') => {
    const res = await fetch(
      `/api/files?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}` +
        `&rel_path=${encodeURIComponent(relPath)}`
    );
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/files`);
    }
    return res.json() as Promise<{ ok: boolean; columns: string[]; rows: (string | number)[][] }>;
  },

  /** Source URL for the Audio Speech preview player (traversal-guarded). */
  mediaUrl: (userId: string, projectId: string, relPath: string) =>
    `/api/files/media?user_id=${encodeURIComponent(userId)}` +
    `&project_id=${encodeURIComponent(projectId)}` +
    `&rel_path=${encodeURIComponent(relPath)}`,

  /** Read a text file from inside the project sandbox (traversal-guarded). */
  readFile: async (userId: string, projectId: string, relPath: string) => {
    const res = await fetch(
      `/api/files/read?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}` +
        `&rel_path=${encodeURIComponent(relPath)}`
    );
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/files/read`);
    }
    return res.json() as Promise<ReadFileResponse>;
  },

  saveKeys: (userId: string, keys: { deepseek?: string; hf?: string }, provider: string) =>
    post<{ ok: boolean; message: string }>('/api/keys', {
      user_id: userId,
      keys,
      provider,
    }),

  terminal: (command: string, cwd: string, userId: string, projectId: string) =>
    post<{ ok: boolean; output?: string; cwd?: string; error?: string }>('/api/terminal', {
      command,
      cwd,
      user_id: userId,
      project_id: projectId,
    }),

  agent: (
    message: string,
    userId: string,
    projectId: string,
    history: Array<{ role: string; content: string }>,
    context?: AgentRequestContext
  ) =>
    post<AgentResponse>('/api/agent', {
      message,
      user_id: userId,
      project_id: projectId,
      history,
      // Only sent when present: an empty buffer must not look like a corpus
      // the agent can read (the backend falls back to the sandbox instead).
      ...(context?.corpus ? { corpus: context.corpus } : {}),
      ...(context?.ttl ? { ttl: context.ttl } : {}),
    }),

  agentTools: () =>
    fetch('/api/agent/tools').then(r => r.json()) as Promise<{
      ok: boolean;
      tools: Array<{ name: string; description: string }>;
    }>,

  healthReport: (ttl: string) =>
    post<{ ok: boolean; error?: string; health: HealthReport }>('/api/health_report', { ttl }),

  divergence: (textA: string, textB: string) =>
    post<{
      ok: boolean;
      error?: string;
      divergence?: { jsd?: number; chi2_p_value?: number; cosine_similarity?: number; [k: string]: unknown };
      log_odds?: { columns: string[]; rows: (string | number)[][] };
    }>('/api/divergence', { text_a: textA, text_b: textB }),
};
