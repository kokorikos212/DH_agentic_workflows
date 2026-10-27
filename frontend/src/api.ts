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

/** One agent node parsed from the Obsidian workflow vault. */
export interface WorkflowGraphNode {
  id: string;
  label: string;
  group: 'agent_node';
  model: string;
  /** Full note body (profile + system-prompt block) shown in the inspector. */
  systemPrompt: string;
}

/** A directed data-flow edge, derived from an `outputs` wikilink. */
export interface WorkflowGraphEdge {
  from: string;
  to: string;
  arrows: 'to';
  label: 'passesOutputTo';
}

export interface WorkflowGraphResponse {
  ok: boolean;
  nodes: WorkflowGraphNode[];
  edges: WorkflowGraphEdge[];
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
   */
  kind?: 'playlist' | 'audio';
  /** Absolute paths of every file a playlist harvest downloaded. */
  files?: string[];
  /** Folder a playlist harvest wrote into (`input/audio/<playlist title>/`). */
  directory?: string;
  /** Project-relative path of that folder — feeds the ZIP download link. */
  directory_rel_path?: string;
  /** Project-relative path of the harvested audio — feeds the MP3 link. */
  audio_rel_path?: string;
  playlist_title?: string;
  /** Sandbox-relative path of the transcript Markdown written by this run. */
  rel_path?: string;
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
  /** Set when the tool started a managed background job (e.g. a collection
   *  download); the SPA follows it through the job endpoints. */
  job_id?: string;
}

/** What the user is looking at, sent beside the message so the agent's
 *  corpus/graph tools can read it without the model passing it as an argument. */
export interface AgentRequestContext {
  corpus?: string;
  ttl?: string;
}

/** One entry in the agent run trace returned by ``/api/agent``. It mirrors
 *  the server's ``[agent]`` log: LLM calls, tool executions, the final reply,
 *  and failures. Timings are seconds. */
export interface AgentTelemetryEntry {
  kind: 'llm' | 'tool' | 'reply' | 'error' | 'limit' | 'paused';
  iteration?: number;
  seconds?: number;
  model?: string;
  tool_calls?: number;
  tool?: string;
  status?: 'done' | 'error';
  chars?: number;
  message?: string;
}

export interface AgentResponse {
  ok: boolean;
  reply?: string;
  error?: string;
  tool_calls?: AgentToolCallResult[];
  telemetry?: AgentTelemetryEntry[];
  /** The telemetry cell this run belongs to (also on `/api/agent`). */
  cell_id?: string;
  /** Low-level cell events; absent on servers that only return `telemetry`. */
  events?: AgentTelemetryEvent[];
  /** The run was stopped by the operator rather than completing or failing.
   *  `reply` then says so; a paused run must not be rendered as an error. */
  paused?: boolean;
}

/** Reply to `POST /api/agent/pause`. */
export interface AgentPauseResponse {
  ok: boolean;
  cell_id?: string;
  /** `pause-pending` while the loop finishes its in-flight step;
   *  `not-running` when the run finished before the click landed. */
  status?: 'pause-pending' | 'not-running';
  error?: string;
}

/** The six event kinds the cell colours and icons differently. */
export type AgentTelemetryType =
  | 'thought'
  | 'tool_call'
  | 'tool_result'
  | 'warning'
  | 'error'
  | 'metric';

/** One entry in a run's live "Thought & Telemetry Cell". */
export interface AgentTelemetryEvent {
  timestamp: string;
  agent_id: string;
  task_id: string;
  event_type: AgentTelemetryType;
  label: string;
  detail?: Record<string, unknown> | null;
  /** Milliseconds since the start of the run, stamped by the server. */
  elapsed_ms: number;
}

export interface AgentSessionTrace {
  session_id: string;
  agent_name: string;
  task_description: string;
  status: string;
  events: AgentTelemetryEvent[];
  total_duration_ms: number;
}

/** First line of `/api/agent/stream`: identity and task for the cell. */
export interface AgentStreamStart {
  type: 'start';
  cell_id: string;
  agent_id: string;
  task_description: string;
  status: string;
}

export interface AgentStreamEventEnvelope {
  type: 'telemetry';
  cell_id: string;
  event: AgentTelemetryEvent;
}

/** Last line of the stream: the reply plus the complete trace. */
export interface AgentStreamFinal extends AgentResponse {
  type: 'final';
  status?: string;
  total_duration_ms?: number;
  trace?: AgentSessionTrace;
}

export interface AgentStreamHandlers {
  onStart?: (start: AgentStreamStart) => void;
  onEvent?: (event: AgentTelemetryEvent) => void;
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

/** A safe-download checkpoint: the worker is paused and waits for the
 *  operator's continue/stop decision. */
export interface CheckpointSnapshot {
  percent: number;
  detail: string;
}

export interface JobSnapshot<R = ChannelJobResult | IngestResponse> {
  id: string;
  kind: string;
  status: 'queued' | 'running' | 'paused' | 'completed' | 'failed' | 'cancelled';
  progress: number;
  stage: string;
  detail: string;
  /** Present only while `status === 'paused'` (safe-download checkpoint). */
  checkpoint?: CheckpointSnapshot | null;
  /** The most recent lines only — a sliding window, not the whole log. */
  logs: string[];
  /** Every line ever written; `log_start` is the absolute index of `logs[0]`.
   *  Pollers use both so the window can slide without skipping lines. */
  log_total: number;
  log_start: number;
  result?: R | null;
  error?: string | null;
  started_at?: number | null;
  finished_at?: number | null;
}

export interface JobStatusResponse<R = ChannelJobResult | IngestResponse> {
  ok: boolean;
  error?: string;
  job?: JobSnapshot<R>;
}

/** Build the body shared by the JSON and streaming agent endpoints.
 *
 * Only the buffers actually present are sent: an empty buffer must not look
 * like a corpus the agent can read (the backend falls back to the sandbox). */
function agentPayload(
  message: string,
  userId: string,
  projectId: string,
  history: Array<{ role: string; content: string }>,
  context?: AgentRequestContext
) {
  return {
    message,
    user_id: userId,
    project_id: projectId,
    history,
    ...(context?.corpus ? { corpus: context.corpus } : {}),
    ...(context?.ttl ? { ttl: context.ttl } : {}),
  };
}

/** Read one NDJSON agent stream: `start`, telemetry events, then `final`.
 *
 * Shared by a fresh run and a resumed checkpoint so both transports are
 * parsed identically; the callbacks fire as each envelope arrives. */
async function streamAgent(
  path: string,
  body: unknown,
  handlers: AgentStreamHandlers,
  signal?: AbortSignal
): Promise<AgentStreamFinal> {
  const res = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) {
    throw new Error(`API ${res.status} on ${path}`);
  }
  if (!res.body) {
    throw new Error('this browser cannot read a response stream');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let final: AgentStreamFinal | null = null;

  const consume = (line: string) => {
    const text = line.trim();
    if (!text) return;
    const envelope = JSON.parse(text) as
      | AgentStreamStart
      | AgentStreamEventEnvelope
      | AgentStreamFinal;
    if (envelope.type === 'start') {
      handlers.onStart?.(envelope);
    } else if (envelope.type === 'telemetry') {
      handlers.onEvent?.(envelope.event);
    } else if (envelope.type === 'final') {
      final = envelope;
    }
  };

  for (;;) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value, { stream: !done });
    let newline = buffer.indexOf('\n');
    while (newline >= 0) {
      consume(buffer.slice(0, newline));
      buffer = buffer.slice(newline + 1);
      newline = buffer.indexOf('\n');
    }
    if (done) break;
  }
  consume(buffer);
  if (!final) {
    throw new Error('the agent stream ended without a final envelope');
  }
  return final;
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

  /** Load this project's Obsidian workflow vault as a Vis.js graph.
   *
   *  Each agent node carries the full note body as `systemPrompt`, so the
   *  inspector needs no second request when a node is selected. */
  workflowGraph: async (userId: string, projectId: string) => {
    const query = new URLSearchParams({
      user_id: userId,
      project_id: projectId,
    });
    const res = await fetch(`/api/discourse/workflow-graph?${query}`);
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/discourse/workflow-graph`);
    }
    return (await res.json()) as WorkflowGraphResponse;
  },

  /** Persist the reviewed Turtle graph in the user's sandbox `graphs/`. */
  saveGraph: (userId: string, projectId: string, ttl: string) =>
    post<SaveGraphResponse>('/api/graphs/save', {
      user_id: userId,
      project_id: projectId,
      ttl,
    }),

  /** Show the folder that holds a saved graph in the machine's file manager.
   *  The browser cannot navigate an http page to `file://`, so the backend
   *  opens the validated directory with the desktop's opener. */
  revealGraph: (userId: string, relPath: string) =>
    post<{ ok: boolean; error?: string }>('/api/graphs/reveal', {
      user_id: userId,
      rel_path: relPath,
    }),

  sparql: (ttl: string, query: string) =>
    post<SparqlResponse>('/api/sparql', { ttl, query }),

  ingestStream: (
    url: string,
    format: string,
    language: string,
    userId: string,
    projectId: string,
    downloadOnly = false
  ) =>
    post<IngestResponse>('/api/ingest', {
      mode: 'stream',
      url,
      format,
      language,
      // With downloadOnly the pipeline stops after saving the audio; Whisper
      // runs later, from the transcription panel.
      download_only: downloadOnly,
      user_id: userId,
      project_id: projectId,
    }),

  /** Start a download as a managed job and poll `jobStatus` for its live log:
   *  playlist size, the current track, and the completed count as they happen.
   *
   *  A backend without background jobs ignores the flag and runs the harvest
   *  inside the request, answering with the full `IngestResponse` and no
   *  `job_id`; the caller falls back to that result instead of losing a
   *  download that already succeeded. */
  downloadStreamJob: (
    url: string,
    format: string,
    userId: string,
    projectId: string
  ) =>
    post<IngestResponse & { job_id?: string }>('/api/ingest', {
      mode: 'stream',
      url,
      format,
      // The download stops when the audio is on disk; Whisper starts from the
      // transcription panel once the job hands its audio over.
      download_only: true,
      background: true,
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

  jobStatus: async <R = ChannelJobResult | IngestResponse>(
    jobId: string
  ): Promise<JobStatusResponse<R>> => {
    // `no-store` stops a proxy from replaying an old snapshot; the timeout
    // stops a wedged gateway from hanging the poll loop forever.
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 30_000);
    try {
      const res = await fetch(`/api/jobs/${jobId}`, {
        cache: 'no-store',
        signal: controller.signal,
      });
      if (!res.ok) throw new Error(`API ${res.status} on /api/jobs/${jobId}`);
      return (await res.json()) as JobStatusResponse<R>;
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        throw new Error(`job status timed out on /api/jobs/${jobId}`);
      }
      throw err;
    } finally {
      clearTimeout(timer);
    }
  },

  /** Ask a managed job to stop, or release a safe-download checkpoint. */
  jobControl: async (
    jobId: string,
    action: 'stop' | 'continue'
  ): Promise<{ ok: boolean; changed: boolean; error?: string; job?: JobSnapshot }> => {
    const res = await fetch(`/api/jobs/${jobId}/control`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action }),
    });
    if (!res.ok) throw new Error(`API ${res.status} on /api/jobs/${jobId}/control`);
    return res.json();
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

  /** Attachment link for one sandbox file (traversal-guarded server-side). */
  downloadUrl: (userId: string, projectId: string, relPath: string) =>
    `/api/files/download?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}` +
      `&rel_path=${encodeURIComponent(relPath)}`,

  /** Attachment link packing a sandbox folder (a playlist) into one ZIP. */
  downloadZipUrl: (userId: string, projectId: string, relPath: string) =>
    `/api/files/download_zip?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}` +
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

  getKeys: async (userId: string) => {
    const res = await fetch(`/api/keys?user_id=${encodeURIComponent(userId)}`);
    if (!res.ok) throw new Error(`API ${res.status} on /api/keys`);
    return res.json() as Promise<{
      ok: boolean;
      keys: { [name: string]: string };
      provider: string;
    }>;
  },

  saveKeys: (
    userId: string,
    keys: { deepseek?: string; hf?: string; brave?: string },
    provider: string
  ) =>
    post<{ ok: boolean; message: string; rejected?: string[] }>('/api/keys', {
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
    post<AgentResponse>(
      '/api/agent',
      agentPayload(message, userId, projectId, history, context)
    ),

  /** Ask a streamed run to stop at its next safe boundary.
   *
   * The loop finishes the tool or model step already in flight, then ends
   * with a `paused` final envelope; the UI shows `pause-pending` until that
   * envelope arrives. An unknown `cell_id` means the run already finished. */
  pauseAgent: (cellId: string) =>
    post<AgentPauseResponse>('/api/agent/pause', { cell_id: cellId }),

  /** Run the agent and read its telemetry cell while the work is happening.
   *
   * The response is newline-delimited JSON: `start`, then one
   * `telemetry` envelope per event, then `final`. The callback fires for
   * every event as it arrives, so the cell grows live; the promise resolves
   * with the final reply and the authoritative trace. */
  agentStream: (
    message: string,
    userId: string,
    projectId: string,
    history: Array<{ role: string; content: string }>,
    context: AgentRequestContext | undefined,
    handlers: AgentStreamHandlers = {},
    signal?: AbortSignal
  ): Promise<AgentStreamFinal> =>
    streamAgent(
      '/api/agent/stream',
      agentPayload(message, userId, projectId, history, context),
      handlers,
      signal
    ),

  /** Resume the checkpoint left by a paused run.
   *
   * The server kept the conversation, tool log and any queued tool calls; the
   * continuation re-enters that loop under a new cell id. A missing or already
   * consumed checkpoint arrives as a failed `final` envelope. */
  continueAgentStream: (
    cellId: string,
    handlers: AgentStreamHandlers = {},
    signal?: AbortSignal
  ): Promise<AgentStreamFinal> =>
    streamAgent(
      '/api/agent/continue/stream',
      { cell_id: cellId },
      handlers,
      signal
    ),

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
