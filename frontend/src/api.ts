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

/** One curated question → query use case in the SPARQL assistant's toolbase. */
export interface SparqlAssistantExample {
  id: string;
  name: string;
  description: string;
  questions: string[];
  query: string;
  habermasian: boolean;
}

/** The sub-agent's answer: a query ready to drop into the editor. `fallback`
 *  means the model was unavailable and a worked example was loaded instead. */
export interface SparqlAssistantResponse {
  ok: boolean;
  query: string;
  explanation?: string;
  examples?: SparqlAssistantExample[];
  fallback?: boolean;
  error?: string;
  model?: string;
  provider?: string;
  graph?: { loaded: boolean; triples: number; error?: string };
}

/** One agent node parsed from the Obsidian workflow vault. */
export interface WorkflowGraphNode {
  id: string;
  label: string;
  group: 'agent_node';
  /** Pipeline recipe this agent belongs to; `"default"` when undeclared. */
  pipeline: string;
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

/** One native Obsidian ``.canvas`` file in a project's research vault. */
export interface ObsidianCanvasSummary {
  name: string;
  /** Vault-relative path, the handle accepted by the serve endpoint. */
  path: string;
  node_count: number;
  edge_count: number;
  /** Set when the file exists but could not be read as a canvas. */
  error?: string;
}

export type ObsidianCanvasSide = 'top' | 'right' | 'bottom' | 'left';

/** One spatial node, preserving Obsidian's x/y/width/height coordinates. */
export interface ObsidianCanvasNode {
  id: string;
  type: 'file' | 'group' | 'text' | 'link' | string;
  x: number;
  y: number;
  width: number;
  height: number;
  label: string;
  is_agent: boolean;
  /** File nodes only: the path exactly as written in the canvas. */
  file?: string;
  /** File nodes only: the resolved vault-relative path, when it exists. */
  note_path?: string;
  /** File nodes only: the referenced note or asset could not be found. */
  missing?: boolean;
  note_error?: string;
  /** Present for notes typed ``agent-workflow-node``. */
  agent_id?: string;
  model?: string;
  pipeline?: string;
  systemPrompt?: string;
  /** Text nodes only. */
  text?: string;
  /** Link nodes only. */
  url?: string;
}

/** An Obsidian edge, preserved as authored (sides, ends and label). */
export interface ObsidianCanvasEdge {
  id?: string;
  fromNode: string;
  toNode: string;
  fromSide?: ObsidianCanvasSide;
  toSide?: ObsidianCanvasSide;
  fromEnd?: 'none' | 'arrow';
  toEnd?: 'none' | 'arrow';
  label?: string;
  color?: string;
}

export interface ObsidianCanvasListResponse {
  ok: boolean;
  canvases?: ObsidianCanvasSummary[];
  error?: string;
}

export interface ObsidianCanvasResponse {
  ok: boolean;
  canvas_name?: string;
  path?: string;
  nodes?: ObsidianCanvasNode[];
  edges?: ObsidianCanvasEdge[];
  error?: string;
}

/** Result of writing an agent's prompt back into its workflow note. */
export interface SaveAgentPromptResponse {
  ok: boolean;
  agent_id?: string;
  /** The body as persisted (line endings normalised, outer newlines trimmed). */
  system_prompt?: string;
  /** Vault-relative path of the note that was edited. */
  note_path?: string;
  bytes?: number;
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
  /** Files this run wrote into the project sandbox, newest first. */
  files?: AgentCreatedFile[];
  /** Uncapped count; `files` holds at most the server's report limit. */
  files_total?: number;
  files_truncated?: boolean;
}

/** One artifact a run produced in the caller's project sandbox. */
export interface AgentCreatedFile {
  /** Absolute path on the machine running the server. */
  path: string;
  /** Sandbox-relative POSIX path; the stable identity when merging a
   *  pause segment with its continuation. */
  rel_path: string;
  name: string;
  /** Absolute folder the reveal button opens. */
  folder: string;
  size: number;
  /** ISO timestamp of the write that produced this row. */
  modified: string;
  change: 'created' | 'updated';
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

/** One leg of a message between two agents in the same workflow.
 *
 * `sent` and `received` share a `message_id`, so the chat can show two
 * halves of one consultation. `failed` keeps the attempted text and carries
 * the reason the peer never answered. */
export interface CanvasChatPeer {
  message_id: string;
  direction: 'sent' | 'received' | 'failed';
  from_agent: string;
  from_label: string;
  to_agent: string;
  to_label: string;
  text: string;
  error?: string;
}

export interface CanvasChatAgentMessage extends CanvasChatPeer {
  type: 'agent_message';
}

/** One turn in a Screen 4 agent chat cell.
 *
 * `error` marks a failed assistant turn; `content` keeps whatever text had
 * streamed before the failure, so a dropped connection does not erase the
 * partial answer. `peer` marks an inter-agent message rather than a turn:
 * it is shown in the transcript but is not sent back as conversation
 * history, because the caller already consumed it as a tool result. */
export interface CanvasChatMessage {
  role: 'user' | 'assistant';
  content: string;
  error?: string;
  peer?: CanvasChatPeer;
}

export interface CanvasChatStart {
  type: 'start';
  /** Names this turn for the pause/continue routes. */
  run_id: string;
  agent_id: string;
  label: string;
  model: string;
  temperature: number | null;
  /** Other agents in the same vault this turn may consult. Empty means the
   *  caller has no peer-messaging tool for this vault. */
  peers?: Array<{ agent_id: string; label: string }>;
}

export interface CanvasChatDelta {
  type: 'delta';
  text: string;
}

/** The stream acknowledges that a pause actually stopped the provider
 *  stream (not merely that the request was accepted), and that Continue
 *  has released it. */
export interface CanvasChatControl {
  type: 'paused' | 'resumed';
  run_id: string;
}

export interface CanvasChatFinal {
  type: 'final';
  ok: boolean;
  agent_id?: string;
  model?: string;
  reply?: string;
  error?: string;
}

/** Reply from `POST /api/discourse/canvas-agent-chat/transcribe`.
 *
 * `text` is draft dictation, already stripped server-side; the composer
 * inserts it and the user decides whether to send it. The Hugging Face
 * Whisper checkpoint that produced it travels back as `model`. */
export interface TranscribeResponse {
  ok: boolean;
  text?: string;
  model?: string;
  error?: string;
}

export interface CanvasChatHandlers {
  onStart?: (start: CanvasChatStart) => void;
  onDelta?: (text: string) => void;
  onAgentMessage?: (message: CanvasChatAgentMessage) => void;
  onPaused?: () => void;
  onResumed?: () => void;
}

export interface CanvasChatControlResponse {
  ok: boolean;
  run_id: string;
  status: 'pause-pending' | 'running' | 'not-running';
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

/** Read one persona-chat NDJSON stream: `start`, `delta`…, `final`.
 *
 * A rejected request (unknown agent, missing vault, no key) arrives as a
 * single `final` envelope with `ok: false`, so errors and replies share one
 * control path in the chat cell. */
async function streamCanvasChat(
  body: unknown,
  handlers: CanvasChatHandlers,
  signal?: AbortSignal
): Promise<CanvasChatFinal> {
  const path = '/api/discourse/canvas-agent-chat';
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
  let final: CanvasChatFinal | null = null;

  const consume = (line: string) => {
    const text = line.trim();
    if (!text) return;
    const envelope = JSON.parse(text) as
      | CanvasChatStart
      | CanvasChatDelta
      | CanvasChatAgentMessage
      | CanvasChatControl
      | CanvasChatFinal;
    if (envelope.type === 'start') {
      handlers.onStart?.(envelope);
    } else if (envelope.type === 'delta') {
      handlers.onDelta?.(envelope.text);
    } else if (envelope.type === 'agent_message') {
      handlers.onAgentMessage?.(envelope);
    } else if (envelope.type === 'paused') {
      handlers.onPaused?.();
    } else if (envelope.type === 'resumed') {
      handlers.onResumed?.();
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
    throw new Error('the agent chat stream ended without a final envelope');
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

  /** List the project's native Obsidian ``.canvas`` layouts.
   *
   *  The picker sends each entry's vault-relative `path` back to
   *  {@link obsidianCanvas}. A malformed canvas is one entry carrying an
   *  `error`, not a failed listing. */
  obsidianCanvases: async (userId: string, projectId: string) => {
    const query = new URLSearchParams({
      user_id: userId,
      project_id: projectId,
    });
    const res = await fetch(`/api/discourse/obsidian-canvas?${query}`);
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/discourse/obsidian-canvas`);
    }
    return (await res.json()) as ObsidianCanvasListResponse;
  },

  /** Serve one parsed spatial layout by its vault-relative path. */
  obsidianCanvas: async (
    userId: string,
    projectId: string,
    canvas: string
  ) => {
    const query = new URLSearchParams({
      user_id: userId,
      project_id: projectId,
      canvas,
    });
    const res = await fetch(`/api/discourse/obsidian-canvas?${query}`);
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/discourse/obsidian-canvas`);
    }
    return (await res.json()) as ObsidianCanvasResponse;
  },

  /** Persist an edited persona prompt into the agent's Markdown note.
   *
   *  The note stays the single source of truth: the next chat turn re-reads
   *  it server-side, and the UI replaces its local copy with the returned
   *  `system_prompt`. Frontmatter is preserved by the backend. */
  saveAgentPrompt: (
    userId: string,
    projectId: string,
    agentId: string,
    prompt: string
  ) =>
    post<SaveAgentPromptResponse>('/api/discourse/agent-prompt', {
      user_id: userId,
      project_id: projectId,
      agent_id: agentId,
      prompt,
    }),

  /** Hold a conversation with one vault agent.
   *
   * The agent's persona prompt is read server-side from its Obsidian note on
   * every message; the browser owns each agent's transcript and posts the
   * trailing turns as `history`. */
  canvasAgentChat: (
    userId: string,
    projectId: string,
    agentId: string,
    userMessage: string,
    history: CanvasChatMessage[],
    handlers: CanvasChatHandlers = {},
    signal?: AbortSignal
  ): Promise<CanvasChatFinal> =>
    streamCanvasChat(
      {
        user_id: userId,
        project_id: projectId,
        agent_id: agentId,
        user_message: userMessage,
        history: history.map(({ role, content }) => ({ role, content })),
      },
      handlers,
      signal
    ),

  /** Hold a live persona reply at its next provider chunk. The reply keeps
   *  its text and its place: Continue releases the same stream. */
  pauseCanvasChat: (runId: string) =>
    post<CanvasChatControlResponse>(
      `/api/discourse/canvas-agent-chat/${encodeURIComponent(runId)}/pause`,
      {}
    ),

  /** Release a reply paused with {@link pauseCanvasChat}. */
  continueCanvasChat: (runId: string) =>
    post<CanvasChatControlResponse>(
      `/api/discourse/canvas-agent-chat/${encodeURIComponent(runId)}/continue`,
      {}
    ),

  /** End a live persona reply. Cancel wakes a paused server generator, which
   *  a client abort alone cannot reach. */
  cancelCanvasChat: (runId: string) =>
    post<CanvasChatControlResponse>(
      `/api/discourse/canvas-agent-chat/${encodeURIComponent(runId)}/cancel`,
      {}
    ),

  /** Dictate into the composer: the browser records a clip, the server runs
   *  a Hugging Face Whisper checkpoint, and the transcript comes back as
   *  draft text. Nothing is sent to the agent by this call. */
  transcribeAudio: async (
    audio: Blob,
    signal?: AbortSignal
  ): Promise<TranscribeResponse> => {
    const form = new FormData();
    // The router accepts any container ffmpeg can decode; the filename only
    // keeps the multipart part legible in server logs.
    const extension = audio.type.includes('mp4')
      ? 'm4a'
      : audio.type.includes('ogg')
        ? 'ogg'
        : 'webm';
    form.append('audio', audio, `dictation.${extension}`);
    const path = '/api/discourse/canvas-agent-chat/transcribe';
    const res = await fetch(path, { method: 'POST', body: form, signal });
    let payload: TranscribeResponse;
    try {
      payload = (await res.json()) as TranscribeResponse;
    } catch {
      throw new Error(`API ${res.status} on ${path}`);
    }
    if (!res.ok || !payload.ok) {
      return {
        ok: false,
        error: payload.error || `Transcription failed (API ${res.status}).`,
      };
    }
    return payload;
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

  /** Show the folder holding an agent-produced sandbox file. The path is
   *  re-resolved and confined to the project sandbox server-side. */
  revealFile: (userId: string, projectId: string, relPath: string) =>
    post<{ ok: boolean; folder?: string; error?: string }>(
      '/api/files/reveal',
      { user_id: userId, project_id: projectId, rel_path: relPath }
    ),

  sparql: (ttl: string, query: string) =>
    post<SparqlResponse>('/api/sparql', { ttl, query }),

  /** The SPARQL assistant's curated use cases (including the six
   *  deliberative-quality metrics), used for the panel's example chips. */
  sparqlAssistantExamples: async () => {
    const res = await fetch('/api/sparql/assistant/examples');
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/sparql/assistant/examples`);
    }
    return (await res.json()) as {
      ok: boolean;
      examples: SparqlAssistantExample[];
      error?: string;
    };
  },

  /** Ask the sub-agent for a query. On success the returned `query` is ready
   *  to load into the editor; the caller decides whether to replace it. */
  sparqlAssistant: (
    message: string,
    userId: string,
    projectId: string,
    ttl: string,
    history: { role: 'user' | 'assistant'; content: string }[] = []
  ) =>
    post<SparqlAssistantResponse>('/api/sparql/assistant', {
      message,
      user_id: userId,
      project_id: projectId,
      ttl,
      history,
    }),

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
