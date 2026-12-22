// src/api.ts — typed client for the Talos FastAPI backend (/api/*).
// Mirrors the shapes of the interfaces declared in App.tsx.
import { apiFetch, apiUrl, createStreamWatchdog } from './apiConfig';

export interface GraphNodeData {
  id: string;
  label: string;
  type: 'ibis:Issue' | 'ibis:Position' | 'schema:Person' | 'schema:Organization'
    | 'prov:Activity' | 'skos:Concept' | 'ex:SpeechAct' | 'ex:Evidence'
    | 'ex:PolicyInstrument' | 'ex:Resource';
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
  /** Which synthesis engine actually produced the graph. */
  engine?: 'plurals' | 'legacy' | 'legacy_fallback';
  engine_info?: {
    profile?: string;
    provider?: string;
    model?: string;
    agents?: string[];
    triples?: number;
    invariants?: string[];
    fallback?: boolean;
    fallback_reason?: string;
    reason?: string;
    failed?: boolean;
    failure_reason?: string;
    failure_reason_code?: string;
  };
  nodes: GraphNodeData[];
  edges: GraphEdgeData[];
  health: HealthReport;
}

export type SynthesisJobStatus = 'pending' | 'running' | 'completed' | 'failed';

export interface SynthesisSubmitResponse {
  ok: boolean;
  job_id?: string;
  audit_id?: string;
  status?: SynthesisJobStatus;
  progress_step?: string;
  progress_label?: string;
  deduplicated?: boolean;
  status_url?: string;
  error?: string;
}

export interface SynthesisJobSummary {
  job_id: string;
  audit_id: string;
  status: SynthesisJobStatus;
  ok?: boolean;
  progress_step?: string;
  progress_label?: string;
  created_at?: string;
  updated_at?: string;
  completed_at?: string;
  elapsed_ms?: number | null;
  corpus_hash?: string;
  text_chars?: number;
  genre?: string;
  engine?: string;
  requested_model?: string;
  model?: string;
  profile?: string;
  project_id?: string;
  label?: string;
  text_preview?: string;
  ttl_chars?: number;
  html_chars?: number;
  triples?: number;
  node_count?: number;
  edge_count?: number;
  error?: string;
  note?: string;
}

export interface SynthesisStatusResponse extends Partial<SynthesizeResponse> {
  job_id: string;
  audit_id: string;
  status: SynthesisJobStatus;
  ok: boolean;
  progress_step?: string;
  progress_label?: string;
  progress?: { step?: string; label?: string; updated_at?: string };
  created_at?: string;
  updated_at?: string;
  started_at?: string;
  completed_at?: string;
  elapsed_ms?: number | null;
  error?: string;
  note?: string;
  ttl?: string;
  html?: string;
  model?: string;
  profile?: string;
  label?: string;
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
  /** The turn's slow-System-2 private trace, when DeepThought ran. */
  deep_thought?: DeepThoughtTrace;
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
  /** Optional node colour; small-world runs use it for Louvain clusters. */
  color?: string;
}

/** A directed edge: an `outputs` wikilink or a small-world neighbour link. */
export interface WorkflowGraphEdge {
  from: string;
  to: string;
  arrows: 'to';
  label: 'passesOutputTo' | 'linkedTo';
  /** Bridge/shortcut edges are drawn in the warning colour. */
  color?: string;
}

/** One topology demonstration offered by the RDF dropdown and setup form. */
export interface TopologyDemoSummary {
  topology: 'line' | 'small_world' | 'scale_free' | 'modular';
  label: string;
  title: string;
  analog: string;
  description: string;
  num_agents: number;
  rounds: number;
  send_prob: number;
  spy_degree: number;
  seed: number;
  seed_passage: string;
  canary_phrase: string;
  scenario_path: string;
  scenario_title: string;
  scenario_topic: string;
  params: Record<string, number | string>;
}

/** The subset carried by a preview graph for prefilling the setup form. */
export type TopologyDefaults =
  Omit<TopologyDemoSummary, 'scenario_topic'>
  & { scheme?: string };

/** Run metrics carried beside a small-world RDF payload. */
export interface ExperimentNetworkGraphMeta {
  experiment_id: string;
  topology?: string;
  topology_label?: string;
  kind?: 'run' | 'preview';
  nodes: number;
  edges: number;
  clusters: number;
  rounds: number;
  final_coverage: number | null;
  metrics: Record<string, unknown>;
  params?: Record<string, unknown>;
  log_path?: string | null;
  seed_passage?: string | null;
  canary_phrase?: string | null;
  scenario_path?: string | null;
  scenario_title?: string | null;
  analog?: string | null;
  description?: string | null;
  defaults?: TopologyDefaults;
  canvas_path: string;
  manifest_path: string;
  /** Palette entries for the RDF legend. */
  legend?: Array<{ color: string; label: string }>;
}

export interface WorkflowGraphResponse {
  ok: boolean;
  nodes: WorkflowGraphNode[];
  edges: WorkflowGraphEdge[];
  network?: ExperimentNetworkGraphMeta;
  /** Persona folder the graph was read from. */
  folder?: string;
  error?: string;
}

/** One project-relative folder that contains persona notes. */
export interface PersonaFolderSummary {
  folder: string;
  label: string;
  persona_count: number;
  is_default?: boolean;
}

export interface PersonaFolderListResponse {
  ok: boolean;
  folders: PersonaFolderSummary[];
  default_folder: string;
  error?: string;
}

/** One repository folder inside the user's Verse safe. */
export interface VerseRepositorySummary {
  path: string;
  label: string;
  persona_count: number;
  is_active: boolean;
}

export interface VerseInfoResponse {
  ok: boolean;
  name?: string;
  rel_path?: string;
  used_bytes?: number;
  quota_bytes?: number;
  active_repository?: string | null;
  repositories?: VerseRepositorySummary[];
  error?: string;
}

export interface VerseUploadResponse {
  ok: boolean;
  uploaded?: number;
  bytes?: number;
  used_bytes?: number;
  quota_bytes?: number;
  detected_repository?: string | null;
  repositories?: VerseRepositorySummary[];
  conflicts?: string[];
  error?: string;
}

export interface VerseMutationResponse {
  ok: boolean;
  active_repository?: string | null;
  repositories?: VerseRepositorySummary[];
  rel_path?: string;
  deleted?: string;
  cleared_repository?: boolean;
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
  /** A generated temporary schema, not yet saved as an experiment. */
  draft?: boolean;
  /** A generated and saved experiment schema. */
  schema?: boolean;
  /** For a draft: the vault canvas it was materialized from. */
  source?: string;
  /** For a saved schema: the vault canvas whose topology created it. */
  source_canvas?: string;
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

/** Result of materializing drawn connections as a draft schema canvas. */
export interface CanvasSchemaResponse {
  ok: boolean;
  path?: string;
  nodes?: number;
  edges?: number;
  error?: string;
}

/** Result of promoting a temporary draft into an experiment schema. */
export interface CanvasSchemaSaveResponse extends CanvasSchemaResponse {
  /** Agent cards saved in the schema; now the canvas's whole agent set. */
  active_agents?: number;
  /** True when a previously generated schema was replaced. */
  overwritten?: boolean;
}

/** Result of materializing and promoting a canvas topology in one call. */
export interface CanvasSchemaAutoResponse extends CanvasSchemaSaveResponse {
  /** The temporary draft, written even when promotion was refused. */
  draft_path?: string;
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
  /** Whisper checkpoint that produced the transcript (e.g. `large-v3`). */
  model?: string;
  /** Which ASR engine ran (openai-whisper local). */
  engine?: string;
}

export interface ReadFileResponse {
  ok: boolean;
  content?: string;
  rel_path?: string;
  error?: string;
}

/** Outcome of creating/deleting one sandbox file or folder. */
export interface SandboxFileMutationResponse {
  ok: boolean;
  rel_path?: string;
  deleted?: string;
  kind?: 'file' | 'directory' | string;
  bytes?: number;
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
  username?: string;
  token?: string;
  expires_at?: number;
  expires_in?: number;
  projects?: string[];
}

/** One directory row in the read-only user-database explorer. */
export interface UserFileEntry {
  name: string;
  rel_path: string;
  kind: 'directory' | 'file';
  size: number | null;
  modified: string;
  previewable: boolean;
}

export interface UserFileListResponse {
  ok: boolean;
  error?: string;
  user_id?: string;
  root_label?: string;
  rel_path?: string;
  parent?: string | null;
  entries?: UserFileEntry[];
}

export interface UserFileReadResponse {
  ok: boolean;
  error?: string;
  rel_path?: string;
  size?: number;
  modified?: string;
  binary?: boolean;
  content?: string;
}

/** One concept the search bar resolved, with its optional expansion terms. */
export interface CorpusSearchConcept {
  id: string;
  label: string;
  terms?: string[];
  count?: number;
}

export interface CorpusSearchFilters {
  date_from?: string;
  date_to?: string;
  year?: number | null;
  speaker_id?: string;
  session_id?: string;
  party?: string;
  chamber?: string;
  include_presiding?: boolean;
}

export interface CorpusSearchRequest {
  user_id: string;
  project_id: string;
  query: string;
  concepts?: string[];
  mode: 'all' | 'any';
  filters?: CorpusSearchFilters;
  limit?: number;
  offset?: number;
  /** When set, return speeches similar to this speech instead of text hits. */
  similar_to?: string;
}

export interface CorpusSearchSnippet {
  concept?: string;
  text: string;
  highlights?: Array<{ start: number; end: number }>;
}

export interface CorpusSearchHit {
  speech_id: string;
  speaker: {
    id?: string;
    name: string;
    role?: string;
    party?: string;
    party_id?: string;
  };
  session: {
    id?: string;
    title?: string;
    date?: string;
    year?: number;
    url?: string;
  };
  snippets: CorpusSearchSnippet[];
  /** Full speech text when the detail fixture/endpoint supplies it. */
  full_text?: string;
  score?: number;
  coverage?: string[];
  source_url?: string;
  chamber?: string;
  is_presiding?: boolean;
  char_count?: number;
}

export interface CorpusSpeechDetail {
  ok: boolean;
  error?: string;
  speech_id?: string;
  speaker?: CorpusSearchHit['speaker'];
  session?: CorpusSearchHit['session'];
  snippets?: CorpusSearchSnippet[];
  full_text?: string;
  highlights?: Array<{ start: number; end: number }>;
  context_before?: string[];
  context_after?: string[];
  source_url?: string;
  chamber?: string;
  is_presiding?: boolean;
  char_count?: number;
}

export interface CorpusSearchResponse {
  ok: boolean;
  error?: string;
  query?: string;
  concepts?: CorpusSearchConcept[];
  mode?: 'all' | 'any';
  /** Per-concept and intersection counts, keyed by concept label/id. */
  counts?: Record<string, number>;
  results?: CorpusSearchHit[];
  total?: number;
  limit?: number;
  offset?: number;
  facets?: {
    years?: Array<{ value: number; count: number }>;
    speakers?: Array<{ id: string; label: string; count: number }>;
    parties?: Array<{ id: string; label: string; count: number }>;
    chambers?: Array<{ id: string; label: string; count: number }>;
  };
  elapsed_ms?: number;
  index?: {
    ready?: boolean;
    chunk_count?: number;
    speech_count?: number;
    party_chunk_count?: number;
    party_speech_count?: number;
    party_coverage?: number;
    europarl_row_count?: number;
    europarl_chunk_count?: number;
    europarl_speech_count?: number;
    chambers?: Array<{
      id: string;
      label: string;
      chunk_count: number;
      speech_count: number;
    }>;
    model?: string;
    coverage?: string;
    built_at?: string;
  };
  /** Legacy compatibility flag; the live backend returns false. */
  preview?: boolean;
}

// ── Screen 2 NER / NLP analyst workbench ────────────────────────────────────

/** The five entity classes the deterministic analyser emits. */
export type NlpEntityLabel = 'PER' | 'ORG' | 'LOC' | 'LAW' | 'NUM';

export interface NlpEntitySpan {
  speech_id: string;
  label: NlpEntityLabel;
  text: string;
  start: number;
  end: number;
  source: 'stanza' | 'regex';
  confidence: number;
}

export interface NlpEntityRow {
  text: string;
  label: NlpEntityLabel;
  count: number;
  speech_ids: string[];
  speakers: string[];
  sources: Array<'stanza' | 'regex'>;
}

export interface NlpStylometryCell {
  speaker_id: string;
  display_name: string;
  value: number;
  baseline: number | null;
  delta: number | null;
  /** `persona` when the delta uses a mined baseline; `none` when absent. */
  baseline_scope?: 'persona' | 'corpus' | 'none';
}

export interface NlpStylometryRow {
  metric: string;
  label: string;
  unit: 'rate' | 'tokens' | 'score';
  engine: string;
  values: NlpStylometryCell[];
}

export interface NlpAnnotatedSpeech {
  speech_id: string;
  speaker_id: string;
  speaker_name: string;
  session_date: string;
  session_title: string;
  text: string;
  /** Server-rendered, HTML-escaped markup. It is the only HTML the panel
   *  injects, and every non-mark character is escaped before it is stored. */
  html: string;
  char_count: number;
}

export interface NlpAnalysisBundle {
  ok: boolean;
  error?: string;
  scope: 'speech' | 'query' | 'compare' | 'empty';
  query?: string;
  agent_ids: string[];
  speech_count: number;
  speech_ids: string[];
  entity_table: NlpEntityRow[];
  stylometry: NlpStylometryRow[];
  annotated_speeches: NlpAnnotatedSpeech[];
  entities: NlpEntitySpan[];
  engine: string;
  warnings: string[];
  generated_at: string;
}

export interface NlpAnalysisRequest {
  user_id: string;
  project_id: string;
  speech_ids?: string[];
  agent_id?: string;
  agent_ids?: string[];
  query?: string;
  topic_query?: string;
  top_k?: number;
}

// ── Unified retrieval + NLP workbench ──────────────────────────────────────

export type WorkbenchScope = 'hybrid' | 'slice' | 'speech' | 'agent';

/** One resolved query group: the label and the basic terms it expanded to. */
export interface WorkbenchTermGroup {
  id: string;
  label: string;
  terms: string[];
  count?: number;
}

export interface WorkbenchSnippet {
  concept?: string;
  text: string;
  highlights?: Array<{ start: number; end: number }>;
}

export interface WorkbenchSpeechSummary {
  speech_id: string;
  speaker: CorpusSearchHit['speaker'];
  session: CorpusSearchHit['session'];
  chamber: string;
  snippet: string;
  snippet_concept?: string;
  snippets?: WorkbenchSnippet[];
  highlights: Array<{ start: number; end: number }>;
  /** Expanded retrieval terms used for the matched-text marks. */
  query_terms?: string[];
  score: number;
  sources: string[];
  entity_counts: Partial<Record<NlpEntityLabel, number>>;
  char_count: number;
  has_full_text: boolean;
  agent_id?: string;
  source_url?: string;
}

export interface WorkbenchActiveSpeech {
  speech_id: string;
  speaker: CorpusSearchHit['speaker'];
  session: CorpusSearchHit['session'];
  chamber: string;
  source_url?: string;
  text: string;
  html: string;
  query_highlights: Array<{ start: number; end: number }>;
  entities: NlpEntitySpan[];
  char_count: number;
}

export interface WorkbenchRequest {
  user_id: string;
  project_id: string;
  query: string;
  scope: WorkbenchScope;
  agent_ids?: string[];
  speech_ids?: string[];
  filters?: CorpusSearchFilters;
  entity_types?: NlpEntityLabel[];
  top_k?: number;
  limit?: number;
  offset?: number;
  active_speech_id?: string;
  /** Concept match mode: every resolved concept or any one of them. */
  mode?: 'all' | 'any';
  /** Analyze only these speech ids instead of the whole working set. */
  analyze_speech_ids?: string[];
  /** Run the optional NER/stylometry pass. Defaults to true server-side. */
  analyze?: boolean;
}

export interface WorkbenchResponse {
  ok: boolean;
  error?: string;
  query: string;
  scope: WorkbenchScope | string;
  generated_at: string;
  engine: string;
  analysis_enabled?: boolean;
  match_mode?: 'all' | 'any';
  analyzed_speech_ids?: string[];
  highlight_terms?: string[];
  query_breakdown?: WorkbenchTermGroup[];
  retrieval: {
    source: string;
    source_counts: Record<string, number>;
    elapsed_ms: number;
    total: number;
    returned: number;
    speeches: WorkbenchSpeechSummary[];
  };
  active_speech_id: string;
  active_speech: WorkbenchActiveSpeech;
  stylometry: NlpStylometryRow[];
  entities: NlpEntitySpan[];
  entity_table: NlpEntityRow[];
  summary_counts: {
    speeches: number;
    speakers: number;
    entities_by_type: Partial<Record<NlpEntityLabel, number>>;
    metrics: number;
  };
  warnings: string[];
}

/** Cached starter query the Research Workbench loads on mount. */
export interface WorkbenchTemplateResponse {
  ok: boolean;
  query?: string;
  cached?: boolean;
  response?: WorkbenchResponse;
  error?: string;
}

/** Structured handoff from the retrieval workbench to the Studio. */
export interface StudioHandoff {
  kind: 'retrieval_selection';
  label: string;
  query: string;
  scope: WorkbenchScope;
  active_speech_id: string;
  agent_ids: string[];
  speech_ids: string[];
  excerpts: string[];
  /** Full active speech text passed to the corpus-buffer consumer. */
  text: string;
  /** Authoritative speech/speaker headers forwarded to graph synthesis. */
  metadata?: Record<string, string>;
  entity_filter?: string;
  generated_at: string;
}

async function post<T>(
  path: string,
  body: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const res = await apiFetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    ...(signal ? { signal } : {}),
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
  /** The saved schema the user is looking at, when on a schema canvas. */
  active_schema?: string;
  /** The active Obsidian canvas, when the spatial view is open. */
  active_canvas?: string;
  /** Route this turn to a domain sub-agent (for example
   *  ``gini_chat_analyst``). Omitted means the chat-gini supervisor. */
  subagent?: string;
  /** Screen-2 speech ids the analyst should treat as its working set. */
  active_speeches?: string[];
  /** Speaker ids selected for a cross-speaker comparison. */
  active_agent_ids?: string[];
  /** Shared Main Session id for the bottom Gini drawer. */
  session_id?: string;
  /** Active top-level screen number. */
  screen?: number;
  /** Retrieval query currently on screen. */
  query?: string;
  /** Workbench scope currently selected. */
  scope?: string;
  /** Active transcript speech id. */
  active_speech_id?: string;
  /** Selected agent ids (workbench field). */
  selected_agent_ids?: string[];
  /** Entity type filter currently applied in the workbench. */
  entity_type_filter?: string;
  /** Run the slow System-2 DeepThought protocol for this turn (default on). */
  deep_thought?: boolean;
  /** Force a thinking ceiling; auto uses the adaptive classifier. */
  thinking_tier?: 'auto' | 'trivial' | 'standard' | 'deliberative';
  /** Legacy depth alias: standard/exhaustive force a tier; deep is adaptive. */
  reasoning_depth?: 'standard' | 'deep' | 'exhaustive';
}

/** A navigation request emitted by the agent's open_view tool. The backend
 *  carries it in the final envelope; the SPA, which owns screen state,
 *  applies it. */
export type AgentUiAction =
  | { kind: 'screen'; screen: 1 | 2 | 3 | 4 }
  | { kind: 'network_experiment'; experiment_id: string }
  | { kind: 'canvas'; path: string }
  | { kind: 'experiment_tab';
      tab: 'setup' | 'telemetry' | 'turns' | 'logs' | 'reports' };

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

/** Deterministic evidence check run against the agent's final reply. */
export interface AgentGrounding {
  ok: boolean;
  severe: boolean;
  warnings: string[];
  actions?: Record<string, boolean>;
  tool_calls?: number;
  ui_actions?: AgentUiAction[];
  evidence?: Array<Record<string, unknown>>;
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
  /** Navigation requests emitted by open_view during this run. */
  ui_actions?: AgentUiAction[];
  /** Evidence check for claims made in the final reply. */
  grounding?: AgentGrounding;
  /** The turn's slow-System-2 private trace, when DeepThought ran. */
  deep_thought?: DeepThoughtTrace;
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
  /** Set when the turn was routed to a domain sub-agent. */
  subagent?: string | null;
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

/** One stored record as a memory trace carries it. `text` is capped
 *  server-side; `metadata` is free-form provenance from the ingest file. */
export interface MemoryChunkView {
  chunk_id: string;
  topic: string;
  stance: string;
  text: string;
  score: number;
  metadata: Record<string, unknown>;
}

/** One retrieval decision: the automatic search before the first token,
 *  then one per executed `search_persona_memory` call.
 *
 * `memory_count` is `number | null` because `null` means the gate never
 * counted the archive — not that the archive is empty. `0` is a counted,
 * genuinely empty archive. */
export interface MemorySearchTrace {
  via: 'automatic' | 'tool';
  query: string;
  /** The query actually searched after a flow-control command (`continue`,
   * `συνέχισε`…) inherited the previous substantive question. Equals
   * `query` when nothing was inherited. Optional so traces saved before
   * this field existed still parse. */
  effective_query?: string;
  /** True when `query` was a flow-control command and the search used an
   * earlier substantive question instead. */
  query_inherited?: boolean;
  used: boolean;
  /** True when a cross-encoder reranked this search's candidates. */
  reranked: boolean;
  reason: string;
  memory_count: number | null;
  elapsed_ms: number;
  token_capital: number | null;
  error: string;
  chunks: MemoryChunkView[];
}

export interface CanvasChatMemorySearch {
  type: 'memory_search';
  /** The turn this trace belongs to; matches the `start` envelope. */
  run_id: string;
  agent_id: string;
  trace: MemorySearchTrace;
}

/** One leg of a message between two agents in the same workflow.
 *
 * `sent` and `received` share a `message_id`, so the chat can show two
 * halves of one consultation. `failed` keeps the attempted text and carries
 * the reason the peer never answered. A received message carries the peer's
 * own memory traces, so the caller can see what the peer consulted. */
export interface CanvasChatPeer {
  message_id: string;
  direction: 'sent' | 'received' | 'failed';
  from_agent: string;
  from_label: string;
  to_agent: string;
  to_label: string;
  text: string;
  error?: string;
  memory?: MemorySearchTrace[];
  /** The peer's own private System-2 trace, when it ran DeepThought. */
  deep_thought?: DeepThoughtTrace;
}

export interface CanvasChatAgentMessage extends CanvasChatPeer {
  type: 'agent_message';
}

/** The slow-System-2 trace attached to one turn.
 *
 * The reasoning text is private: it is displayed in a collapsed accordion
 * and never becomes part of the spoken transcript or the sent history. */
export interface DeepThoughtTrace {
  enabled: boolean;
  mode: string;
  reasoning_text: string;
  reasoning_tokens: number;
  self_critique_applied: boolean;
  depth?: string;
  tier?: string;
  thinking_tier?: string;
  thinking_budget?: number;
  thinking_budget_cap?: number;
  actual_reasoning_tokens?: number;
  reserve_tokens?: number;
  max_tokens?: number;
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
  /** Every memory trace the turn produced, in order. */
  memory?: MemorySearchTrace[];
  /** The private System-2 trace; never rendered in the message bubble. */
  deepThought?: DeepThoughtTrace;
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
  /** The automatic retrieval trace. */
  rag?: MemorySearchTrace;
  /** Every trace for the turn, in order. */
  memory?: MemorySearchTrace[];
  /** The turn's slow-System-2 trace, when DeepThought ran. */
  deep_thought?: DeepThoughtTrace;
  /** Where the transcript was saved under Verse/conversations_log. */
  conversation?: { json: string; markdown: string };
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
  onMemorySearch?: (event: CanvasChatMemorySearch) => void;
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

// ── Multi-agent deliberation ────────────────────────────────────────────────

/** Which agents observe every turn: the scheme's speakers or the whole vault. */
export type ObserverRoster = 'scheme' | 'vault';

/** Whether losing the reader stops the run at its next checkpoint. */
export type OnDisconnect = 'stop' | 'continue';

/** How the run reports tokens once a provider call omits usage. */
export type TokenAccounting = 'strict' | 'partial';

/** The role one roster agent plays in a run. */
export type DeliberationRole = 'speaker' | 'observer';

/** The exact run/preview body, without the identity the client adds. */
export interface DeliberationRequest {
  topic: string;
  scheme: string;
  max_chars: number;
  observer_roster: ObserverRoster;
  on_disconnect: OnDisconnect;
  token_accounting: TokenAccounting;
  /** Omit for the server default (true). */
  memory_enabled?: boolean;
  /** Ask for per-turn Apopsis snapshots; the server default is true. */
  apopsis_live?: boolean;
}

/** One tab-ready agent row, shared by the `start` event and a preview.
 *
 * `note_path` is the vault-relative persona note; `log_path` is the
 * run-relative private log, present only once a run folder exists. Components
 * render these paths rather than deriving their own. */
export interface DeliberationRosterAgent {
  agent_id: string;
  label: string;
  role: DeliberationRole;
  model: string;
  temperature: number | null;
  stage: string | null;
  note_path: string;
  log_path: string | null;
  /** Provenance frozen into run.json (additive; older servers omit it). */
  prompt_sha256?: string;
  top_p?: number | null;
  seed?: number | null;
  max_tokens?: number | null;
}

/** One retrieval decision frozen into `run.json` for a turn.
 *
 * `reason` is `retrieved`, `disabled`, `empty`, `error` or another engine
 * reason; `retrieved_chunk_ids` is empty whenever nothing was retrieved. */
export interface DeliberationMemoryRetrieval {
  turn: number;
  role: string;
  agent_id: string;
  query: string;
  reason: string;
  retrieved_chunk_ids: string[];
}

/** One turn's validated evidence, frozen into run.json. */
export interface DeliberationEvidenceRecord {
  turn: number;
  agent_id: string;
  evidence_ids: string[];
  rejected_evidence_ids: string[];
}

/** The `evidence` block of run.json. */
export interface DeliberationEvidenceManifest {
  turns: DeliberationEvidenceRecord[];
}

/** One committed turn's public payload from the `turn` event. */
export interface DeliberationTurn {
  index: number;
  id: string;
  speaker: string;
  agent_id: string;
  label: string;
  move: string;
  target_concept: string;
  ontology_hint: string;
  reply: string;
  /** A network reaction's incoming claim from the edge's sender. */
  incoming_text?: string;
  responds_to: string[];
  relation: string;
  /** Why an attack attacks; absent for every other relation. */
  aspect?: string | null;
  /** The stance the relation expresses (`support`/`conflict`/...). */
  stance?: string | null;
  /** The assertion marker the network receiver stored beside its claim. */
  assertion?: {
    schema?: string;
    structured?: boolean;
    fallback?: boolean;
    warnings?: string[];
  };
  char_count: number;
  max_chars: number;
  /** The provider cap the turn was generated under, when reported. */
  max_tokens?: number | null;
  truncated: boolean;
  /** Provider stop reason (`stop`, `length`) from the committed call. */
  finish_reason?: string;
  /** Why a repair was attempted (`length`, `over_chars`), empty if none. */
  repair?: string;
  /** Why the repair call itself failed, empty when it succeeded. */
  repair_error?: string;
  /** 1 for a clean turn, 2 when one repair call was made. */
  attempts?: number;
  /** Digest of the turn's output contract, for reproducibility. */
  output_contract_sha256?: string;
  /** Structured evidence (Increment 2; an older server omits both arrays). */
  evidence_ids?: string[];
  rejected_evidence_ids?: string[];
}

/** The compact per-turn timing block from the `turn` event.
 *
 * Per-call detail stays in `timings.json`; the token fields are the active
 * speaker's call only and may be `null` when the provider omitted usage. */
export interface DeliberationTurnTiming {
  active_ms: number;
  validation_ms: number;
  commit_ms: number;
  self_observation_ms: number;
  observer_wall_ms: number;
  turn_total_ms: number;
  unaccounted_ms: number;
  active_attempt_count: number;
  observer_call_count: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
}

/** The RAG telemetry a live network receiver turn reports. */
export interface NetworkRagTelemetry {
  used: boolean;
  reason: string;
  chunk_ids: string[];
  elapsed_ms: number;
  memory_count?: number | null;
  query?: string;
  token_capital?: number;
}

/** One committed turn and its timing: the workspace's turn-list entry.
 *
 * `timing` is optional so a server that reports none still parses; the UI
 * renders the absence as "timing not reported", never as zero. */
export interface DeliberationTurnRecord {
  turn: DeliberationTurn;
  timing?: Partial<DeliberationTurnTiming>;
  /** A live network turn's retrieval trace; deliberation reads run.json. */
  retrievals?: DeliberationMemoryRetrieval[];
  /** The full shared trace for a live network reaction, when available. */
  memory?: MemorySearchTrace[];
  /** Full per-edge RAG telemetry from a live network reaction. */
  rag?: NetworkRagTelemetry;
  /** SYSTEM_2 when retrieval was used, SYSTEM_1 otherwise. */
  cognitive_mode?: string;
  /** The reaction's private slow-System-2 trace. */
  deep_thought?: DeepThoughtTrace;
}

/** First event of a deliberation stream: the resolved configuration and the
 *  authoritative roster the workspace builds its spaces from. */
export interface DeliberationStart {
  type: 'start';
  run_id: string;
  /** Vault-relative run folder; the personal-log read resolves this. */
  run_dir: string;
  /** Vault-relative path of the run canvas. */
  canvas_path: string;
  topic: string;
  max_chars: number;
  scheme: string;
  options: {
    observer_roster: ObserverRoster;
    on_disconnect: OnDisconnect;
    token_accounting: TokenAccounting;
    memory_enabled: boolean;
    /** Absent on a server that predates live Apopsis scoring. */
    apopsis_live?: boolean;
    /** The live network's derived or explicit reply-token cap. */
    max_output_tokens?: number;
    /** Digest of the output contract appended to each receiver turn. */
    output_contract_sha256?: string;
    /** The argumentation assertion schema a live network requested. */
    assertion_schema?: string;
    /** Slow System-2 policy for this diffusion run. */
    experiment_config?: ExperimentCognitiveConfig;
  };
  roster: {
    participants: string[];
    observers: string[];
    /** Tab-ready rows, in the same order as `run.json`. */
    agents: DeliberationRosterAgent[];
    skipped: Array<{ agent_id: string; reason: string }>;
  };
  started_at: string;
  turn_plan: Array<{
    index: number;
    speaker: string;
    label: string;
    move: string;
    target_concept: string;
  }>;
  warnings?: string[];
}

/** One turn is about to run; the monitor shows progress from it. */
export interface DeliberationTurnStart {
  type: 'turn_start';
  run_id: string;
  turn: number;
  speaker: string;
  label: string;
  move: string;
  target_concept: string;
  /** Run wall time so far; absent on a server without timing. */
  elapsed_ms?: number;
}

/** One observer's private-log entry for a turn. */
export interface DeliberationObservationEntry {
  agent_id: string;
  label: string;
  stance: string;
  fallback: boolean;
  ms: number;
  /** `null` when the observer's provider call omitted usage. */
  total_tokens: number | null;
}

/** Observer results joined after a turn committed. */
export interface DeliberationObservations {
  type: 'observations';
  run_id: string;
  turn: number;
  /** Joined wall time and summed observer call time; both optional so a
   *  server without timing still parses. */
  timing?: {
    observer_wall_ms?: number;
    observer_compute_ms?: number;
  };
  observers: DeliberationObservationEntry[];
}

// ── Live Apopsis snapshot ───────────────────────────────────────────────────

/** Where the live numbers came from: the in-process engine or a host. */
export type ApopsisLiveSource = 'local' | 'remote';
export type ApopsisLiveStatus =
  | 'submitted' | 'scored' | 'partial' | 'failed';

/** One aspect's dlg/cng pair for a scored node. */
export interface ApopsisLiveAspectScore {
  dlg: number;
  cng: number;
}

export interface ApopsisLiveVoteCounts {
  accept: number;
  reject: number;
  abstain: number;
}

/** One position in the two-level APOPSIS tree.
 *
 * `acceptance`/`quality` are absent, never zero, when a remote service has
 * not scored the position yet; `score_source` names who supplied them. */
export interface ApopsisLivePosition {
  key: string;
  turn_index: number;
  label?: string;
  speaker?: string;
  agent_id?: string;
  claim?: string;
  relation?: string;
  relations?: string[];
  targets?: string[];
  move?: string;
  target_concept?: string;
  ontology_hint?: string;
  evidence_ids?: string[];
  /** `null` when the turn is unvoted: no observer-derived score exists. */
  acceptance?: number | null;
  quality?: number | null;
  aspects?: Record<string, ApopsisLiveAspectScore> | null;
  vote_count?: number;
  status?: 'voted' | 'unvoted';
  aspect_votes?: Record<string, { accept: number; reject: number }>;
  votes?: ApopsisLiveVoteCounts;
  stance_clusters?: Record<string, string[]>;
  score_source?: ApopsisLiveSource | 'analysis' | null;
  [key: string]: unknown;
}

/** One pro/con argument under a position. */
export interface ApopsisLiveArgument {
  key: string;
  turn_index: number;
  from_position?: string;
  to?: string;
  target?: string;
  mapping?: string;
  source_relation?: string;
  annotation?: string | null;
  aspect?: string | null;
  evidence_ids?: string[];
  acceptance?: number | null;
  quality?: number | null;
  aspects?: Record<string, ApopsisLiveAspectScore> | null;
  vote_count?: number;
  status?: 'voted' | 'unvoted';
  votes?: ApopsisLiveVoteCounts;
  score_source?: string;
  [key: string]: unknown;
}

/** One live observer vote, already attributed to a position/argument. */
export interface ApopsisLiveVote {
  key: string;
  turn_index: number;
  agent_id: string;
  username?: string;
  stance?: string;
  vote?: 'accept' | 'reject' | 'abstain';
  aspect?: string | null;
  argument_keys?: string[];
  fallback?: boolean;
  [key: string]: unknown;
}

/** One discourse-metric preset's result; `rows` is a table of values. */
export interface ApopsisLiveMetric {
  ok: boolean;
  columns: string[];
  rows: unknown[][];
  error?: string;
}

export interface ApopsisLiveAspectBreakdown {
  accept: number;
  reject: number;
  supports: number;
  attacks: number;
  weight_acc: number;
  weight_qua: number;
}

/** The snapshot the server sends after each committed turn. */
export interface ApopsisLiveSnapshot {
  /** Saved-snapshot metadata; live events carry these on the envelope. */
  run_id?: string;
  source?: ApopsisLiveSource;
  status?: ApopsisLiveStatus;
  stage: 1 | 2;
  issue: { key: string; label: string };
  roster: {
    participants: string[];
    observers: string[];
    agents: Array<{ agent_id: string; label: string; role: string }>;
  };
  positions: ApopsisLivePosition[];
  arguments: ApopsisLiveArgument[];
  votes: ApopsisLiveVote[];
  metrics: Record<string, ApopsisLiveMetric>;
  aspect_breakdown: Record<string, ApopsisLiveAspectBreakdown>;
  stance_clusters: Record<string, Record<string, string[]>>;
  acceptance_mean: number | null;
  quality_mean: number | null;
  acceptance_median?: number | null;
  quality_median?: number | null;
  voted_turns?: number;
  total_turns?: number;
  scored_positions: number;
  unmatched: unknown[];
  warnings?: string[];
  artifacts?: Record<string, string>;
}

/** One per-turn Apopsis event from the deliberation NDJSON stream. */
export interface ApopsisLiveEvent {
  type: 'apopsis';
  run_id: string;
  turn_index: number;
  source: ApopsisLiveSource;
  status: ApopsisLiveStatus;
  import_id: string;
  snapshot: ApopsisLiveSnapshot;
  warnings: string[];
}

/** The run-level timing block from the `final` event.
 *
 * Read through `Partial` on the envelope, so a server that reports only some
 * of these fields (or none) still parses. */
export interface DeliberationRunTiming {
  duration_ms: number;
  setup_ms: number;
  turns_ms: number;
  teardown_ms: number;
  active_ms: number;
  observer_wall_ms: number;
  observer_compute_ms: number;
  model_ms: number;
  provider_calls: number;
  retries: number;
  total_tokens: number | null;
  tokens_complete: boolean;
  token_reported_calls: number;
  token_missing_calls: number;
  turns_per_minute: number;
  observer_parallelism: number;
}

/** Last event of a stream: the outcome, artifacts and authoritative timing.
 *
 * A pre-run validation failure arrives the same way with `ok: false` and no
 * `run_id`, `artifacts` or `timing`; `status` is `stopped` after a cancel and
 * `failed` when the run broke. */
export interface DeliberationFinal {
  type: 'final';
  ok: boolean;
  status: 'completed' | 'stopped' | 'failed';
  /** Absent when the request was refused before a run was created. */
  run_id?: string;
  error?: string;
  turns_completed: number;
  /** Vault-relative artifact paths, one per run artifact. */
  artifacts?: {
    canvas?: string;
    transcript?: string;
    graph?: string;
    timings?: string;
    agents?: string;
  };
  /** `Partial` so a server without timing still parses; an absent block is
   *  rendered as "timing not reported", never as zero. */
  timing?: Partial<DeliberationRunTiming>;
  warnings?: string[];
}

/** Callbacks fired as each event arrives, in stream order. The terminal
 *  `final` is delivered here and also resolved by the start call. */
export interface DeliberationHandlers {
  onStart?: (start: DeliberationStart) => void;
  onTurnStart?: (event: DeliberationTurnStart) => void;
  onTurn?: (record: DeliberationTurnRecord) => void;
  onObservations?: (event: DeliberationObservations) => void;
  /** One live Apopsis snapshot, after each committed turn and at settle. */
  onApopsis?: (event: ApopsisLiveEvent) => void;
  onFinal?: (final: DeliberationFinal) => void;
}

// ── Network diffusion live stream ──────────────────────────────────────────

/** The live diffusion form, including the scheme the run is prefilled with. */
export interface NetworkDiffusionRequest {
  topology: string;
  num_agents: number;
  seed: number;
  rounds: number;
  send_prob: number;
  spy_degree: number;
  seed_passage: string;
  canary_phrase: string;
  scheme: string;
  max_chars: number;
  /** Optional explicit provider cap; the server derives one from max_chars. */
  max_output_tokens?: number;
  apopsis_live?: boolean;
  memory_enabled?: boolean;
  temperature?: number | null;
  experiment_id?: string;
  k?: number;
  rewire_prob?: number;
  m_edges?: number;
  num_clusters?: number;
  intra_cluster_prob?: number;
  inter_cluster_prob?: number;
  /** Slow System 2 (DeepThought) is the diffusion default. */
  deep_thought?: boolean;
  reasoning_depth?: 'standard' | 'deep' | 'exhaustive';
  /** Explicit fatigue ablation; off enforces System 2. */
  allow_system1_fatigue?: boolean;
}

/** Start envelope: the deliberation shape plus the topology run metadata. */
export interface NetworkDiffusionStart extends DeliberationStart {
  experiment_id?: string;
  topology?: string;
  topology_label?: string;
  nodes?: number;
  edges?: number;
  rounds?: number;
  /** The live network's derived or explicit reply-token cap. */
  max_output_tokens?: number;
  send_prob?: number;
  spy_degree?: number;
  seed_passage?: string;
  canary_phrase?: string;
  attitude_measurement?: boolean;
}

/** Terminal envelope: the deliberation final plus the created run's paths. */
export interface NetworkDiffusionFinal extends DeliberationFinal {
  experiment_id?: string;
  log_path?: string;
  duration_ms?: number;
  apopsis?: {
    acceptance_mean: number | null;
    quality_mean: number | null;
    acceptance_median?: number | null;
    quality_median?: number | null;
    voted_turns?: number;
    total_turns?: number;
    scored_positions: number;
    snapshot_path: string;
  } | null;
  summary?: {
    nodes: number;
    edges: number;
    rounds: number;
    final_coverage: number;
    informed: number;
    subject_total: number;
    messages: number;
    provider_calls: number;
    /** Turns where one repair call was made. */
    repair_attempts?: number;
    /** Turns whose reply still could not be repaired within the budget. */
    truncated_turns?: number;
    /** Reactions that returned the JSON assertion schema. */
    structured_assertions?: number;
    /** Reactions that answered with prose and defaulted to a neutral relation. */
    assertion_fallbacks?: number;
  };
  attitude_audit?: ExperimentAttitudeAudit;
  outcome_metrics?: ExperimentOutcomeMetrics;
}

/** Advisory progress envelope emitted before heavy initialization work. */
export interface NetworkDiffusionStatusEvent {
  type: 'status';
  phase: string;
}

/** Callbacks for the live diffusion stream; event shapes are the panel's. */
export interface NetworkDiffusionHandlers {
  onStatus?: (event: NetworkDiffusionStatusEvent) => void;
  onStart?: (start: NetworkDiffusionStart) => void;
  onTurnStart?: (event: DeliberationTurnStart) => void;
  onTurn?: (record: DeliberationTurnRecord) => void;
  onApopsis?: (event: ApopsisLiveEvent) => void;
  onAttitude?: (event: ExperimentAttitudeEvent) => void;
  onAttitudeAudit?: (event: {
    type: 'attitude_audit';
    attitude_audit: ExperimentAttitudeAudit;
    outcome_metrics: ExperimentOutcomeMetrics;
  }) => void;
  onFinal?: (final: NetworkDiffusionFinal) => void;
}

/** A roster and turn plan resolved before any run exists.
 *
 * `topic` may have been empty in the request; `ok: false` carries the server's
 * reason and no roster. `agents` uses the same row type as a run's roster. */
export interface DeliberationPreview {
  ok: boolean;
  error?: string;
  scheme_path?: string;
  turns?: Array<{ index: number; speaker: string; label: string;
                  move: string; target_concept: string }>;
  participants?: string[];
  observers?: string[];
  agents?: DeliberationRosterAgent[];
  skipped?: Array<{ agent_id: string; reason: string }>;
  provider_calls?: number;
  warnings?: string[];
  memory_enabled?: boolean;
}

/** The retrieval block frozen into `run.json`. */
export interface DeliberationMemoryManifest {
  enabled: boolean;
  snapshot_digest: string;
  retrievals: DeliberationMemoryRetrieval[];
}

/** The slice of `run.json` the provenance panel reads.
 *
 * Increment 2 may add fields; unknown keys are preserved but never trusted. */
export interface DeliberationManifest {
  run_id: string;
  status?: string;
  memory?: DeliberationMemoryManifest;
  /** Increment 2's per-turn evidence; absent on an Increment 1 run. */
  evidence?: DeliberationEvidenceManifest;
  roster?: { agents?: DeliberationRosterAgent[] };
  options?: { memory_enabled?: boolean };
  [key: string]: unknown;
}

/** A manifest read that distinguishes "not flushed yet" from a broken file. */
export type DeliberationManifestRead =
  | { state: 'ok'; manifest: DeliberationManifest }
  | { state: 'pending' }
  | { state: 'error'; error: string };

/** Read one run's `run.json` through the sandbox text endpoint.
 *
 * A missing file is `pending`: the engine can still be flushing its first
 * manifest, so the monitor keeps its last good value and retries rather than
 * showing an error. Malformed or unreadable JSON is a real `error`. */
export async function readDeliberationManifest(
  userId: string,
  projectId: string,
  runDir: string,
  personaFolder?: string,
): Promise<DeliberationManifestRead> {
  const vault = personaFolder || 'Verse/02.research_vault';
  let response: ReadFileResponse;
  try {
    response = await api.readFile(
      userId,
      projectId,
      `${vault}/${runDir.replace(/^\/+/, '')}/run.json`,
    );
  } catch (error) {
    return {
      state: 'error',
      error: error instanceof Error ? error.message : String(error),
    };
  }
  if (!response.ok || typeof response.content !== 'string') {
    const message = response.error ?? 'run.json could not be read';
    return /no such file in the sandbox/i.test(message)
      ? { state: 'pending' }
      : { state: 'error', error: message };
  }
  try {
    const parsed: unknown = JSON.parse(response.content);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return { state: 'error', error: 'run.json is not a JSON object' };
    }
    const manifest = parsed as DeliberationManifest;
    const memory = (manifest as { memory?: unknown }).memory;
    if (memory !== undefined) {
      if (!memory || typeof memory !== 'object' || Array.isArray(memory)) {
        return { state: 'error', error: 'run.json memory block is malformed' };
      }
      const block = memory as Record<string, unknown>;
      if (typeof block.enabled !== 'boolean'
          || typeof block.snapshot_digest !== 'string'
          || !Array.isArray(block.retrievals)) {
        return { state: 'error', error: 'run.json memory block is malformed' };
      }
      for (const item of block.retrievals) {
        if (!item || typeof item !== 'object' || Array.isArray(item)) {
          return {
            state: 'error',
            error: 'run.json memory retrieval is malformed',
          };
        }
        const row = item as Record<string, unknown>;
        if (typeof row.turn !== 'number'
            || typeof row.agent_id !== 'string'
            || typeof row.role !== 'string'
            || !Array.isArray(row.retrieved_chunk_ids)
            || row.retrieved_chunk_ids.some(id => typeof id !== 'string')) {
          return {
            state: 'error',
            error: 'run.json memory retrieval is malformed',
          };
        }
      }
    }
    const roster = (manifest as { roster?: unknown }).roster;
    if (roster !== undefined) {
      if (!roster || typeof roster !== 'object' || Array.isArray(roster)
          || !Array.isArray((roster as { agents?: unknown }).agents)
          || (roster as { agents: unknown[] }).agents.some(
            row => !row || typeof row !== 'object' || Array.isArray(row)
              || typeof (row as { agent_id?: unknown }).agent_id !== 'string')) {
        return { state: 'error', error: 'run.json roster block is malformed' };
      }
    }
    const evidence = (manifest as { evidence?: unknown }).evidence;
    if (evidence !== undefined) {
      if (!evidence || typeof evidence !== 'object' || Array.isArray(evidence)
          || !Array.isArray((evidence as { turns?: unknown }).turns)) {
        return { state: 'error', error: 'run.json evidence block is malformed' };
      }
    }
    return { state: 'ok', manifest };
  } catch {
    return { state: 'error', error: 'run.json is not valid JSON' };
  }
}

// ── Apopsis round-trip artifacts ───────────────────────────────────────────

/** The receipt one completed run's Apopsis submission leaves behind.
 *
 * `base_url`, idempotency keys and payload hashes are deliberately absent:
 * the panel never needs them, and leaving them out keeps a possible URL
 * credential away from the DOM. */
export interface DeliberationApopsisReceipt {
  version?: string;
  run_id?: string;
  transport?: string;
  import_id?: string;
  positions?: Record<string, string>;
  status: 'submitted' | 'scored' | 'partial';
  last_scores_sha256?: string;
  warnings?: string[];
}

/** One turn's acceptance/quality pair. A missing value is absent, never 0. */
export interface DeliberationApopsisScore {
  turn_index: number;
  acceptance?: number | null;
  quality?: number | null;
  vote_count?: number;
  status?: 'voted' | 'unvoted';
}

/** The joined scores file, including turns the service could not match. */
export interface DeliberationApopsisScores {
  run_id?: string;
  scores: DeliberationApopsisScore[];
  unmatched: DeliberationApopsisScore[];
}

/** Which Apopsis artifacts exist in the run folder. */
export interface DeliberationApopsisArtifacts {
  receipt: boolean;
  payload: boolean;
  scores: boolean;
  metrics: boolean;
}

/** A read that separates "not submitted" from "unreadable". */
export type DeliberationApopsisRead =
  | { state: 'absent'; artifacts: DeliberationApopsisArtifacts }
  | {
      state: 'ok';
      receipt: DeliberationApopsisReceipt;
      scores: DeliberationApopsisScores | null;
      artifacts: DeliberationApopsisArtifacts;
    }
  | { state: 'error'; error: string };

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}

function apopsisNumber(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value)
    ? value
    : undefined;
}

function parseApopsisScores(
  parsed: unknown
): { scores: DeliberationApopsisScores } | { error: string } {
  if (!isRecord(parsed)) {
    return { error: 'scores.json is not a JSON object' };
  }
  if (!Array.isArray(parsed.scores)) {
    return { error: 'scores.json has no scores array' };
  }
  const rows: DeliberationApopsisScore[] = [];
  for (const item of parsed.scores) {
    if (!isRecord(item)
        || typeof item.turn_index !== 'number'
        || !Number.isInteger(item.turn_index)) {
      return { error: 'scores.json has a malformed score row' };
    }
    if ((item.acceptance !== undefined && item.acceptance !== null
         && apopsisNumber(item.acceptance) === undefined)
        || (item.quality !== undefined && item.quality !== null
            && apopsisNumber(item.quality) === undefined)) {
      return { error: 'scores.json has a non-numeric score' };
    }
    rows.push({
      turn_index: item.turn_index,
      acceptance: apopsisNumber(item.acceptance),
      quality: apopsisNumber(item.quality),
      vote_count: typeof item.vote_count === 'number'
        && Number.isInteger(item.vote_count)
        ? item.vote_count : undefined,
      status: item.status === 'voted' || item.status === 'unvoted'
        ? item.status : undefined,
    });
  }
  const unmatchedRaw = parsed.unmatched;
  if (unmatchedRaw !== undefined && !Array.isArray(unmatchedRaw)) {
    return { error: 'scores.json has a malformed unmatched list' };
  }
  const unmatched: DeliberationApopsisScore[] = [];
  for (const item of Array.isArray(unmatchedRaw) ? unmatchedRaw : []) {
    if (!isRecord(item)
        || typeof item.turn_index !== 'number'
        || !Number.isInteger(item.turn_index)) {
      return { error: 'scores.json has a malformed unmatched row' };
    }
    unmatched.push({
      turn_index: item.turn_index,
      acceptance: apopsisNumber(item.acceptance),
      quality: apopsisNumber(item.quality),
    });
  }
  return {
    scores: {
      run_id: typeof parsed.run_id === 'string' ? parsed.run_id : undefined,
      scores: rows,
      unmatched,
    },
  };
}

/** Read one run's Apopsis receipt and scores through the sandbox endpoint.
 *
 * A missing receipt is `absent` (not submitted), never an error. A missing
 * `scores.json` is `scores: null`; the panel renders em dashes, never zeros.
 * Artifact existence is probed for the links, so a missing file is visible
 * without a second guess. */
export async function readDeliberationApopsis(
  userId: string,
  projectId: string,
  runDir: string,
  personaFolder?: string,
): Promise<DeliberationApopsisRead> {
  if (!userId || !projectId || !runDir) {
    return {
      state: 'error',
      error: 'user, project and run directory are required',
    };
  }
  const vault = personaFolder || 'Verse/02.research_vault';
  const base = `${vault}/${runDir.replace(/^\/+/, '')}`;
  const read = async (name: string): Promise<ReadFileResponse> => {
    try {
      return await api.readFile(userId, projectId, `${base}/${name}`);
    } catch (error) {
      return {
        ok: false,
        error: error instanceof Error ? error.message : String(error),
      };
    }
  };
  const missing = (response: ReadFileResponse) => (
    !response.ok && /no such file in the sandbox/i.test(response.error ?? '')
  );
  const [receiptResponse, scoresResponse, payloadResponse, metricsResponse] =
    await Promise.all([
      read('apopsis_receipt.json'),
      read('scores.json'),
      read('apopsis_payload.json'),
      read('conversation_metrics.ttl'),
    ]);
  const artifacts: DeliberationApopsisArtifacts = {
    receipt: receiptResponse.ok,
    payload: payloadResponse.ok,
    scores: scoresResponse.ok,
    metrics: metricsResponse.ok,
  };
  if (missing(receiptResponse)) {
    return { state: 'absent', artifacts };
  }
  if (!receiptResponse.ok || typeof receiptResponse.content !== 'string') {
    return {
      state: 'error',
      error: receiptResponse.error ?? 'apopsis_receipt.json could not be read',
    };
  }
  let parsedReceipt: unknown;
  try {
    parsedReceipt = JSON.parse(receiptResponse.content);
  } catch {
    return { state: 'error', error: 'apopsis_receipt.json is not valid JSON' };
  }
  if (!isRecord(parsedReceipt)) {
    return {
      state: 'error',
      error: 'apopsis_receipt.json is not a JSON object',
    };
  }
  const status = parsedReceipt.status;
  if (status !== 'submitted' && status !== 'scored' && status !== 'partial') {
    return {
      state: 'error',
      error: 'apopsis_receipt.json has an unrecognized status',
    };
  }
  const warningsRaw = parsedReceipt.warnings;
  if (warningsRaw !== undefined
      && (!Array.isArray(warningsRaw)
          || warningsRaw.some(item => typeof item !== 'string'))) {
    return {
      state: 'error',
      error: 'apopsis_receipt.json has malformed warnings',
    };
  }
  const positionsRaw = parsedReceipt.positions;
  if (positionsRaw !== undefined && !isRecord(positionsRaw)) {
    return {
      state: 'error',
      error: 'apopsis_receipt.json has malformed positions',
    };
  }
  const positions: Record<string, string> = {};
  for (const [key, value] of Object.entries(
      isRecord(positionsRaw) ? positionsRaw : {})) {
    if (typeof value !== 'string') {
      return {
        state: 'error',
        error: 'apopsis_receipt.json has malformed positions',
      };
    }
    positions[key] = value;
  }
  const receipt: DeliberationApopsisReceipt = {
    version: typeof parsedReceipt.version === 'string'
      ? parsedReceipt.version : undefined,
    run_id: typeof parsedReceipt.run_id === 'string'
      ? parsedReceipt.run_id : undefined,
    transport: typeof parsedReceipt.transport === 'string'
      ? parsedReceipt.transport : undefined,
    import_id: typeof parsedReceipt.import_id === 'string'
      ? parsedReceipt.import_id : undefined,
    positions,
    status,
    last_scores_sha256: typeof parsedReceipt.last_scores_sha256 === 'string'
      ? parsedReceipt.last_scores_sha256 : undefined,
    warnings: Array.isArray(warningsRaw) ? [...warningsRaw] as string[] : [],
  };
  let scores: DeliberationApopsisScores | null = null;
  if (scoresResponse.ok && typeof scoresResponse.content === 'string') {
    let parsedScores: unknown;
    try {
      parsedScores = JSON.parse(scoresResponse.content);
    } catch {
      return { state: 'error', error: 'scores.json is not valid JSON' };
    }
    const result = parseApopsisScores(parsedScores);
    if ('error' in result) {
      return { state: 'error', error: result.error };
    }
    scores = result.scores;
  } else if (!scoresResponse.ok && !missing(scoresResponse)) {
    return {
      state: 'error',
      error: scoresResponse.error ?? 'scores.json could not be read',
    };
  }
  return { state: 'ok', receipt, scores, artifacts };
}

/** One persona note: metadata plus the editable system prompt body. */
export interface AgentNoteResponse {
  ok: boolean;
  error?: string;
  agent_id?: string;
  label?: string;
  model?: string;
  temperature?: number | null;
  stage?: string | null;
  pipeline?: string;
  system_prompt?: string;
  note_path?: string;
  bytes?: number;
  applies_to?: string;
}

/** The editable fields of a persona note. `stage: ''` removes the key.
 *  An omitted metadata field leaves the note's current value unchanged. */
export interface AgentNoteSaveRequest {
  agent_id: string;
  system_prompt: string;
  model?: string;
  temperature?: number;
  stage?: string;
  persona_folder?: string;
}

/** One run folder whose roster includes this agent (workspace discovery). */
export interface DeliberationRunSummary {
  run_dir: string;
  run_id: string;
  status: string;
  started_at: string;
  topic: string;
  canvas_path: string | null;
  label: string;
  log_path: string | null;
}

export interface DeliberationRunsResponse {
  ok: boolean;
  error?: string;
  runs?: DeliberationRunSummary[];
}

/** One saved deliberation run for the project-wide log browser. */
export interface DebateRunSummary {
  run_dir: string;
  run_id: string;
  topic: string;
  status: string;
  started_at: string;
  finished_at: string | null;
  turns: number;
  agents: number;
  has_snapshot: boolean;
  acceptance_mean: number | null;
  quality_mean: number | null;
  acceptance_median?: number | null;
  quality_median?: number | null;
  voted_turns?: number | null;
  total_turns?: number | null;
  scored_positions: number | null;
  scheme: string;
  warnings: number;
}

export interface DebateRunsResponse {
  ok: boolean;
  error?: string;
  runs?: DebateRunSummary[];
}

/** One private observation parsed from `personal_obsidian_logs.md`. */
export interface PersonalLogEntry {
  turn: number;
  speaker_label: string;
  public_claim: string;
  relation: string;
  targets: string[];
  stance: 'support' | 'conflict' | 'reframe' | 'neutral' | 'self';
  note: string;
  fallback: boolean;
}

/** One agent's private log for a run folder.
 *
 * While a live run has logged nothing yet the body is `ok: true` with
 * `pending: true` and empty `entries`/`rdf`; a refused read is `ok: false`
 * data rather than an exception. */
export interface PersonalLogResponse {
  ok: boolean;
  error?: string;
  run_id?: string;
  agent_id?: string;
  label?: string;
  role?: DeliberationRole;
  log_path?: string;
  turns_observed?: number;
  updated?: string;
  pending?: boolean;
  entries?: PersonalLogEntry[];
  rdf?: string;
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
    ...(context?.active_schema
      ? { active_schema: context.active_schema } : {}),
    ...(context?.active_canvas
      ? { active_canvas: context.active_canvas } : {}),
    ...(context?.subagent ? { subagent: context.subagent } : {}),
    ...(context?.active_speeches?.length
      ? { active_speeches: context.active_speeches } : {}),
    ...(context?.active_agent_ids?.length
      ? { active_agent_ids: context.active_agent_ids } : {}),
    ...(context?.session_id ? { session_id: context.session_id } : {}),
    ...(context?.screen ? { screen: context.screen } : {}),
    ...(context?.query ? { query: context.query } : {}),
    ...(context?.scope ? { scope: context.scope } : {}),
    ...(context?.active_speech_id
      ? { active_speech_id: context.active_speech_id } : {}),
    ...(context?.selected_agent_ids?.length
      ? { selected_agent_ids: context.selected_agent_ids } : {}),
    ...(context?.entity_type_filter
      ? { entity_type_filter: context.entity_type_filter } : {}),
    ...(context?.deep_thought !== undefined
      ? { deep_thought: context.deep_thought } : {}),
    ...(context?.thinking_tier
      ? { thinking_tier: context.thinking_tier } : {}),
    ...(context?.reasoning_depth
      ? { reasoning_depth: context.reasoning_depth } : {}),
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
  const watchdog = createStreamWatchdog(signal);
  let res: Response;
  try {
    res = await apiFetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: watchdog.signal,
      timeoutMs: 0,
    });
  } catch (err) {
    watchdog.dispose();
    throw err;
  }
  if (!res.ok) {
    watchdog.dispose();
    throw new Error(`API ${res.status} on ${path}`);
  }
  if (!res.body) {
    watchdog.dispose();
    throw new Error('this browser cannot read a response stream');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let final: AgentStreamFinal | null = null;

  const consume = (line: string) => {
    const text = line.trim();
    if (!text) return;
    if (/^\{[^}]*"type"\s*:\s*"heartbeat"/.test(text)) return;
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
    if (!done) watchdog.touch();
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
  watchdog.dispose();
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
  const watchdog = createStreamWatchdog(signal);
  let res: Response;
  try {
    res = await apiFetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: watchdog.signal,
      timeoutMs: 0,
    });
  } catch (err) {
    watchdog.dispose();
    throw err;
  }
  if (!res.ok) {
    watchdog.dispose();
    throw new Error(`API ${res.status} on ${path}`);
  }
  if (!res.body) {
    watchdog.dispose();
    throw new Error('this browser cannot read a response stream');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let final: CanvasChatFinal | null = null;

  const consume = (line: string) => {
    const text = line.trim();
    if (!text) return;
    if (/^\{[^}]*"type"\s*:\s*"heartbeat"/.test(text)) return;
    const envelope = JSON.parse(text) as
      | CanvasChatStart
      | CanvasChatMemorySearch
      | CanvasChatDelta
      | CanvasChatAgentMessage
      | CanvasChatControl
      | CanvasChatFinal;
    if (envelope.type === 'start') {
      handlers.onStart?.(envelope);
    } else if (envelope.type === 'memory_search') {
      handlers.onMemorySearch?.(envelope);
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
    if (!done) watchdog.touch();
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
  watchdog.dispose();
  if (!final) {
    throw new Error('the agent chat stream ended without a final envelope');
  }
  return final;
}

/** One scenario note under `EXPERIMENTS/Senarios` for the experiment picker.
 *  A malformed note is one entry carrying `error`, not a failed listing. */
export interface ExperimentScenarioSummary {
  title: string;
  path: string;
  max_chars: number;
  error?: string;
}

/** One schema canvas under `EXPERIMENTS/Schemas`. */
export interface ExperimentSchemaSummary {
  name: string;
  path: string;
  node_count: number;
  edge_count: number;
  error?: string;
}

/** One cast member implied by a schema canvas. */
export interface ExperimentSchemaAgent {
  agent_id: string;
  label: string;
  note_path: string;
  model: string;
  temperature?: number | null;
}

/** The cast and pass chain of a schema, independent of a scenario. */
export interface ExperimentSchemaDetailResponse {
  ok: boolean;
  name?: string;
  path?: string;
  sha256?: string;
  agents?: ExperimentSchemaAgent[];
  edges?: string[][];
  closed_loop?: boolean;
  error?: string;
}

/** One small-world run under `EXPERIMENTS/Networks`. */
export interface ExperimentNetworkSummary {
  experiment_id: string;
  path: string;
  manifest_path: string;
  canvas_path: string;
  topology: string;
  topology_label: string;
  scenario_path: string | null;
  scenario_title: string | null;
  nodes: number;
  edges: number;
  shortcuts: number;
  clusters: number;
  clustering: number | null;
  average_shortest_path: number | null;
  diameter: number | null;
  rounds: number;
  send_prob: number | null;
  final_coverage: number | null;
  generated_at: string | null;
  log_path?: string | null;
  error?: string;
}

/** Body of the setup form's "Generate & view" action. */
export interface CreateNetworkExperimentRequest {
  topology: string;
  num_agents: number;
  seed: number;
  rounds: number;
  send_prob: number;
  spy_degree: number;
  seed_passage: string;
  canary_phrase: string;
  experiment_id?: string;
  k?: number;
  rewire_prob?: number;
  m_edges?: number;
  num_clusters?: number;
  intra_cluster_prob?: number;
  inter_cluster_prob?: number;
  antipodal_seeding?: boolean;
  source_seed_ids?: string[];
  target_seed_ids?: string[];
  target_seed_passage?: string;
}

export interface CreateNetworkExperimentResponse {
  ok: boolean;
  error?: string;
  experiment_id?: string;
  path?: string;
  canvas_path?: string;
  scenario_path?: string;
  topology?: string;
  log_path?: string;
  apopsis?: {
    acceptance_mean: number | null;
    quality_mean: number | null;
    acceptance_median?: number | null;
    quality_median?: number | null;
    voted_turns?: number;
    total_turns?: number;
    scored_positions: number;
    snapshot_path: string;
  } | null;
  summary?: {
    nodes: number;
    edges: number;
    shortcuts: number;
    clustering: number;
    rounds: number;
    final_coverage: number;
  };
}

/** One persona the experiment form can cast, with its archive footprint.
 *  `source` says where the prompt lives; a library-only agent reports
 *  `in_vault: false` and needs a binding note before a schema can use it. */
export interface ExperimentAgentSummary {
  agent_id: string;
  label: string;
  model: string;
  memory_count: number | null;
  source: 'library' | 'vault';
  note_path: string;
  in_vault: boolean;
}

export interface ExperimentOptionsResponse {
  ok: boolean;
  error?: string;
  scenarios: ExperimentScenarioSummary[];
  schemas: ExperimentSchemaSummary[];
  networks: ExperimentNetworkSummary[];
  topologies: TopologyDemoSummary[];
  agents: ExperimentAgentSummary[];
}

export interface ExperimentTurnPlan {
  index: number;
  speaker: string;
  label: string;
  target: string | null;
  target_label: string | null;
}

/** The validated chain, produced without calling a model. */
export interface ExperimentPreview {
  ok: boolean;
  error?: string;
  scenario?: { title: string; path: string; sha256: string };
  schema?: { name: string; path: string; sha256: string };
  cast?: Array<{
    agent_id: string;
    label: string;
    note_path: string;
    model: string;
    temperature: number | null;
  }>;
  turns?: ExperimentTurnPlan[];
  max_chars?: number;
  closed_loop?: boolean;
  provider_calls?: number;
  warnings?: string[];
}

export interface ExperimentCallMetrics {
  model: string;
  ms: number;
  prompt_chars: number;
  completion_chars: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  attempts: number;
  truncated: boolean;
}

/** One turn's replayable execution envelope. */
export interface ExperimentExecutionEnvelope {
  agent_id: string;
  turn_index: number | null;
  phase: string;
  system_prompt: string;
  style_vector: Record<string, number> | null;
  persona_anchor: string;
  dialogue_scenario: string;
  rag_interpretation_method: string;
  retrieved_chunk_ids: string[];
  model_id: string;
  temperature: number | null;
  repetition_penalty: number | null;
  cognitive_mode: 'SYSTEM_1' | 'SYSTEM_2';
  cognitive_budget: number;
  rag_context_budget: number;
  thinking_budget_cap: number;
}

export interface ExperimentLikertAxis {
  axis_id: string;
  label_en: string;
  label_el: string;
  scale_min: number;
  scale_max: number;
  rationale: string;
}

export interface ExperimentAttitudeVector {
  scores: Record<string, number>;
  rationales: Record<string, string>;
  stage: 'pre' | 'post';
}

export interface ExperimentQuestionnaireResult {
  instrument_id: string;
  pre_deliberation_survey: Record<string, ExperimentAttitudeVector>;
  post_deliberation_survey: Record<string, ExperimentAttitudeVector>;
  stance_shift_vector: Record<string, Record<string, number>>;
  mean_abs_stance_shift: number;
  pre_variance: number;
  post_variance: number;
  polarization_variance_delta: number;
  group_breakdowns: Record<string, Record<string, unknown>>;
  per_agent_mean_abs_shift?: Record<string, number>;
  initial_reference_points?: Record<string, number>;
  warnings?: string[];
}

export interface ExperimentAttitudeAudit {
  enabled: boolean;
  instrument: { instrument_id: string; axes: ExperimentLikertAxis[] };
  value_anchors: Record<string, string[]>;
  initial_reference_points: Record<string, number>;
  questionnaire: ExperimentQuestionnaireResult;
  prospect?: Record<string, unknown>;
}

export interface ExperimentOutcomeMetrics {
  dqi_components?: Record<string, number | Record<string, unknown>>;
  canary_survival_rate?: number | null;
  style_diversity?: number;
  cognitive_budget_mean?: number;
  deliberative_quality_score?: Record<string, number | Record<string, unknown>>;
}

export interface ExperimentStart {
  type: 'start';
  run_id: string;
  log_path: string;
  overview_path: string;
  scenario: { title: string; path: string };
  schema: { name: string; path: string };
  cast: Array<{
    agent_id: string;
    label: string;
    note_path: string;
    model: string;
  }>;
  turns: ExperimentTurnPlan[];
  max_chars: number;
  closed_loop: boolean;
  started_at: string;
  experiment_config?: ExperimentCognitiveConfig;
  attitude_measurement?: boolean;
}

/** One experiment run's slow-System-2 policy, echoed in start and turns. */
export interface ExperimentCognitiveConfig {
  cognitive_mode: string;
  deep_thought: boolean;
  reasoning_depth: string;
  thinking_tier: string;
  initial_token_capital: number;
  enforce_slow_system2: boolean;
}

export interface ExperimentAppend {
  type: 'append';
  run_id: string;
  markdown: string;
  offset: number;
}

export interface ExperimentTurnEvent {
  type: 'turn';
  run_id: string;
  phase: 'consideration' | 'statement';
  index: number;
  agent_id: string;
  label: string;
  target: string | null;
  text: string;
  chars: number;
  metrics: ExperimentCallMetrics;
  /** The automatic retrieval trace, when the run recorded one. */
  rag?: MemorySearchTrace;
  /** Every memory trace for the turn, in order. */
  memory?: MemorySearchTrace[];
  /** The private System-2 reasoning trace, rendered in the turn inspector. */
  deep_thought?: DeepThoughtTrace;
  experiment_config?: ExperimentCognitiveConfig;
  /** Replayable prompt/style/decoding provenance for this turn. */
  execution_envelope?: ExperimentExecutionEnvelope;
}

/** One pre/post questionnaire answer streamed before the audit is complete. */
export interface ExperimentAttitudeEvent {
  type: 'attitude';
  run_id: string;
  stage: 'pre' | 'post';
  agent_id: string;
  label: string;
  vector: ExperimentAttitudeVector;
  value_anchors: string[];
}

export interface ExperimentFinal {
  type: 'final';
  ok: boolean;
  status: 'complete' | 'cancelled' | 'failed';
  run_id?: string;
  log_path?: string;
  turns_completed: number;
  error?: string;
  metrics?: {
    calls: number;
    ms: number;
    total_tokens: number | null;
    chars: number;
    turns: number;
  };
  warnings?: string[];
  experiment_config?: ExperimentCognitiveConfig;
  /** Where the run's transcript was saved under Verse/conversations_log. */
  conversation?: { json: string; markdown: string };
  /** Pre/post attitude measurement, when the run opted in. */
  attitude_audit?: ExperimentAttitudeAudit;
  /** DQI-4, canary survival and Q(M), when the run produced them. */
  outcome_metrics?: ExperimentOutcomeMetrics;
  /** Extra sidecars written beside the log. */
  artifacts?: Record<string, string>;
}

export type ExperimentEvent =
  | ExperimentStart
  | ExperimentAppend
  | ExperimentTurnEvent
  | ExperimentAttitudeEvent
  | ExperimentFinal
  | {
      type: 'phase';
      phase:
        | 'consideration'
        | 'statements'
        | 'attitude_pre'
        | 'attitude_post';
      index: number;
      total: number;
    };

export interface ExperimentHandlers {
  onEvent?: (event: ExperimentEvent) => void;
  onStart?: (event: ExperimentStart) => void;
  onAppend?: (event: ExperimentAppend) => void;
  onPhase?: (event: { phase: string; index: number; total: number }) => void;
  onTurn?: (event: ExperimentTurnEvent) => void;
  onAttitude?: (event: ExperimentAttitudeEvent) => void;
  onFinal?: (event: ExperimentFinal) => void;
}

export interface ExperimentLogRun {
  run_id: string;
  started_at: string;
  status: string;
  turns: Array<{
    phase: string;
    index: number;
    agent_id: string;
    label: string;
    target: string | null;
    chars: number;
    ms: number;
  }>;
  error?: string;
}

export interface ExperimentLogSummary {
  path: string;
  title: string;
  scenario: string;
  schema: string;
  run_count: number;
  last_run_at: string;
  last_status: string;
  runs: ExperimentLogRun[];
}

/** One sidecar row: a turn's text and the memory trace recorded with it. */
export interface ExperimentMemoryEntry {
  run_id: string;
  phase: 'consideration' | 'statement' | 'reaction' | 'seed_reaction';
  index: number;
  agent_id: string;
  label: string;
  target: string | null;
  text: string;
  trace: MemorySearchTrace;
}

export interface ExperimentLogDetail {
  ok: boolean;
  error?: string;
  path?: string;
  raw?: string;
  runs?: ExperimentLogRun[];
  /** `debate-run` when this detail came from a saved deliberation run. */
  kind?: 'experiment-log' | 'debate-run';
  /** Every memory sidecar row, in the order the run wrote them. */
  memory?: ExperimentMemoryEntry[];
  /** False when the run predates memory traces (no sidecar file). */
  memory_available?: boolean;
  /** The network run this log belongs to, when the log names one. */
  experiment_id?: string | null;
  /** The saved Apopsis snapshot and round-trip artifacts for a network run. */
  apopsis?: {
    snapshot?: ApopsisLiveSnapshot;
    receipt?: DeliberationApopsisReceipt;
    scores?: DeliberationApopsisScores;
  } | null;
  /** Browser-safe metadata for a saved deliberation run. */
  debate?: {
    run_id: string;
    topic: string;
    status: string;
    started_at: string;
    finished_at: string | null;
    scheme_path: string;
    turn_count: number;
    agent_count: number;
    warnings: string[];
    artifacts: Record<string, string>;
    snapshot_source: 'local' | 'remote' | null;
  };
}

/** One branching report row. `path` is the opaque handle the viewer
 *  passes back to `getExperimentReport`; a broken report carries `error`. */
export interface ExperimentReportSummary {
  run_id: string;
  topic: string;
  generated_at: string;
  path: string;
  turns: number;
  mean_divergence: number | null;
  error?: string;
}

export interface ExperimentReportTurn {
  branch_id: string;
  step: number;
  speaker: string;
  utterance_text: string;
  mode_used: string;
  rag_chunks_retrieved: string[];
  rag_reason: string;
  token_capital_remaining: number;
  rag_query: string;
  rag_used: boolean;
  memory_count: number | null;
  rag_chunks: MemoryChunkView[];
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  elapsed_ms?: number;
  /** Absent on reports written before memory traces existed. */
  memory?: MemorySearchTrace;
}

export interface ExperimentReportSection {
  turns: ExperimentReportTurn[];
  mode_counts?: Record<string, number>;
  tokens?: {
    prompt_tokens: number | null;
    completion_tokens: number | null;
    chars: number;
  };
  rag_chunks?: string[];
}

export interface ExperimentReportBranch extends ExperimentReportSection {
  event: string;
}

export interface ExperimentReportDivergenceStep {
  step: number;
  a_chars: number;
  b_chars: number;
  similarity: number;
  divergence: number;
}

export interface ExperimentReportAgent {
  label: string;
  model: string;
  agent_id: string;
  note: string;
  memory_count: number | null;
}

export interface ExperimentReport {
  schema: string;
  run_id?: string;
  generated_at?: string;
  topic: string;
  agents?: Record<string, ExperimentReportAgent>;
  config?: Record<string, unknown>;
  freeze?: { step: number; history_digest: string };
  baseline?: ExperimentReportSection;
  branches?: Record<string, ExperimentReportBranch>;
  divergence?: {
    metric: string;
    steps: ExperimentReportDivergenceStep[];
    mean_divergence: number;
  };
  isolation?: {
    isolation_verified?: boolean;
    distinct_histories?: boolean;
    shared_turn_objects?: number;
    events_scoped?: boolean;
    [key: string]: unknown;
  };
}

/** Read one deliberation NDJSON stream: `start`, `turn_start`, then one
 *  `turn`/`observations` pair per scheme turn, ending with one `final`.
 *
 * Uses the same incremental reader as `streamCanvasChat`: decode UTF-8
 * chunk-wise, split on newlines, JSON-parse each non-empty line. A request
 * the server refuses before a run exists is a single `final` envelope with
 * `ok: false`, so progress and rejection share one parser. The final envelope
 * is retained and returned; a stream that ends without one is a transport
 * failure, not a completed run, so it throws instead of resolving. */
async function streamDeliberation(
  body: unknown,
  handlers: DeliberationHandlers,
  signal?: AbortSignal
): Promise<DeliberationFinal> {
  const path = '/api/discourse/deliberation/run';
  const watchdog = createStreamWatchdog(signal);
  let res: Response;
  try {
    res = await apiFetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: watchdog.signal,
      timeoutMs: 0,
    });
  } catch (err) {
    watchdog.dispose();
    throw err;
  }
  if (!res.ok) {
    watchdog.dispose();
    throw new Error(`API ${res.status} on ${path}`);
  }
  if (!res.body) {
    watchdog.dispose();
    throw new Error('this browser cannot read a response stream');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let final: DeliberationFinal | null = null;

  const consume = (line: string) => {
    const text = line.trim();
    if (!text) return;
    if (/^\{[^}]*"type"\s*:\s*"heartbeat"/.test(text)) return;
    const envelope = JSON.parse(text) as
      | DeliberationStart
      | DeliberationTurnStart
      | (DeliberationTurnRecord & { type: 'turn'; run_id: string })
      | DeliberationObservations
      | ApopsisLiveEvent
      | DeliberationFinal;
    if (envelope.type === 'start') {
      handlers.onStart?.(envelope);
    } else if (envelope.type === 'turn_start') {
      handlers.onTurnStart?.(envelope);
    } else if (envelope.type === 'turn') {
      handlers.onTurn?.(envelope);
    } else if (envelope.type === 'observations') {
      handlers.onObservations?.(envelope);
    } else if (envelope.type === 'apopsis') {
      handlers.onApopsis?.(envelope);
    } else if (envelope.type === 'final') {
      final = envelope;
      handlers.onFinal?.(envelope);
    }
  };

  for (;;) {
    const { value, done } = await reader.read();
    if (!done) watchdog.touch();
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
  watchdog.dispose();
  if (!final) {
    throw new Error('the deliberation stream ended without a final envelope');
  }
  return final;
}

/** Read one live network diffusion's NDJSON stream.
 *
 * The envelopes intentionally match the multi-agent monitor's vocabulary, so
 * the same turn cards and live Apopsis view render both kinds of run. A
 * request refused before the graph is built is a single `final` with
 * `ok: false`, which keeps progress and rejection on one parser. */
async function streamNetworkDiffusion(
  body: Record<string, unknown>,
  handlers: NetworkDiffusionHandlers,
  signal?: AbortSignal
): Promise<NetworkDiffusionFinal> {
  const path = '/api/discourse/experiments/network/run';
  const watchdog = createStreamWatchdog(signal);
  let res: Response;
  try {
    res = await apiFetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: watchdog.signal,
      timeoutMs: 0,
    });
  } catch (err) {
    watchdog.dispose();
    throw err;
  }
  if (!res.ok) {
    watchdog.dispose();
    throw new Error(`API ${res.status} on ${path}`);
  }
  if (!res.body) {
    watchdog.dispose();
    throw new Error('this browser cannot read a response stream');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let final: NetworkDiffusionFinal | null = null;

  const consume = (line: string) => {
    const text = line.trim();
    if (!text) return;
    if (/^\{[^}]*"type"\s*:\s*"heartbeat"/.test(text)) return;
    const envelope = JSON.parse(text) as
      | NetworkDiffusionStatusEvent
      | NetworkDiffusionStart
      | DeliberationTurnStart
      | (DeliberationTurnRecord & { type: 'turn'; run_id: string })
      | ApopsisLiveEvent
      | ExperimentAttitudeEvent
      | {
          type: 'attitude_audit';
          attitude_audit: ExperimentAttitudeAudit;
          outcome_metrics: ExperimentOutcomeMetrics;
        }
      | NetworkDiffusionFinal;
    if (envelope.type === 'status') {
      handlers.onStatus?.(envelope);
    } else if (envelope.type === 'start') {
      handlers.onStart?.(envelope);
    } else if (envelope.type === 'turn_start') {
      handlers.onTurnStart?.(envelope);
    } else if (envelope.type === 'turn') {
      handlers.onTurn?.(envelope);
    } else if (envelope.type === 'apopsis') {
      handlers.onApopsis?.(envelope);
    } else if (envelope.type === 'attitude') {
      handlers.onAttitude?.(envelope);
    } else if (envelope.type === 'attitude_audit') {
      handlers.onAttitudeAudit?.(envelope);
    } else if (envelope.type === 'final') {
      final = envelope;
      handlers.onFinal?.(envelope);
    }
  };

  for (;;) {
    const { value, done } = await reader.read();
    if (!done) watchdog.touch();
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
  watchdog.dispose();
  if (!final) {
    throw new Error('the diffusion stream ended without a final envelope');
  }
  return final;
}

/** Read one experiment NDJSON stream: `start`, `append` per log chunk,
 *  `phase`/`turn` progress, ending with one `final`.
 *
 * Same incremental reader as `streamDeliberation`: decode UTF-8 chunk-wise,
 * split on newlines, JSON-parse each non-empty line. A refused request is a
 * single `final` envelope with `ok: false`, so rejection and progress share
 * one parser. A stream that ends without a final envelope is a transport
 * failure, not a completed run, so it throws instead of resolving. */
async function streamExperiment(
  body: Record<string, unknown>,
  handlers: ExperimentHandlers,
  signal?: AbortSignal
): Promise<ExperimentFinal> {
  const path = '/api/discourse/experiments/run';
  const watchdog = createStreamWatchdog(signal);
  let res: Response;
  try {
    res = await apiFetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: watchdog.signal,
      timeoutMs: 0,
    });
  } catch (err) {
    watchdog.dispose();
    throw err;
  }
  if (!res.ok) {
    watchdog.dispose();
    throw new Error(`API ${res.status} on ${path}`);
  }
  if (!res.body) {
    watchdog.dispose();
    throw new Error('this browser cannot read a response stream');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let final: ExperimentFinal | null = null;

  const consume = (line: string) => {
    const text = line.trim();
    if (!text) return;
    if (/^\{[^}]*"type"\s*:\s*"heartbeat"/.test(text)) return;
    const envelope = JSON.parse(text) as ExperimentEvent;
    handlers.onEvent?.(envelope);
    if (envelope.type === 'start') {
      handlers.onStart?.(envelope);
    } else if (envelope.type === 'append') {
      handlers.onAppend?.(envelope);
    } else if (envelope.type === 'phase') {
      handlers.onPhase?.(envelope);
    } else if (envelope.type === 'turn') {
      handlers.onTurn?.(envelope);
    } else if (envelope.type === 'attitude') {
      handlers.onAttitude?.(envelope);
    } else if (envelope.type === 'final') {
      final = envelope;
      handlers.onFinal?.(envelope);
    }
  };

  for (;;) {
    const { value, done } = await reader.read();
    if (!done) watchdog.touch();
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
  watchdog.dispose();
  if (!final) {
    throw new Error('the experiment stream ended without a final envelope');
  }
  return final;
}

/** One local telemetry boot directory, as returned by /api/telemetry/runs. */
export interface TelemetryRunSummary {
  run_id: string;
  path: string;
  pid: number;
  started_at_iso: string;
  age_days: number;
  size_bytes: number;
  event_counts: Record<string, number>;
  closed: boolean;
  live: boolean;
  compressed_streams: string[];
}

/** The 50 MB / 20-day retention verdict and the dock's disk meter. */
export interface TelemetryRetentionStatus {
  logs_root: string;
  active_run_id: string | null;
  total_size_bytes: number;
  total_size_mb: number;
  threshold_bytes: number;
  threshold_mb: number;
  max_age_days: number;
  expired_runs: TelemetryRunSummary[];
  triggered: boolean;
  message: string;
}

/** One compact line from a split telemetry stream. */
export interface TelemetryEventRecord {
  ts: string;
  run_id: string;
  subsystem: string;
  event: string;
  level: string;
  data: Record<string, unknown>;
}

/** One saved transcript under `<project>/Verse/conversations_log`. */
export interface SavedConversationSummary {
  name: string;
  markdown_name: string;
  conversation_id: string;
  title: string;
  kind: string;
  turns: number;
  started_at: string;
  updated_at: string;
  cognitive_mode: string;
  deep_thought_enabled: boolean;
  bytes: number;
  modified: string;
}

export interface SavedConversationList {
  ok: boolean;
  directory: string;
  conversations: SavedConversationSummary[];
  error?: string;
}

export interface SavedConversationRecord {
  version: number;
  conversation_id: string;
  kind: string;
  title: string;
  user_id: string;
  project_id: string;
  cognitive_mode: string;
  deep_thought_enabled: boolean;
  started_at: string;
  updated_at: string;
  turns: Array<{
    index: number;
    role: string;
    agent_id: string;
    label: string;
    timestamp: string;
    text: string;
    deep_thought: Partial<DeepThoughtTrace>;
    rag: {
      reason?: string;
      query?: string;
      effective_query?: string;
      chunk_ids?: string[];
    };
    metadata?: Record<string, unknown>;
  }>;
  name?: string;
}

export const api = {
  synthesize: (text: string, userId: string, projectId: string,
               genre?: DiscourseGenre,
               engine: 'plurals' | 'legacy' = 'plurals',
               metadata?: Record<string, string>) =>
    post<SynthesisSubmitResponse>('/api/synthesize_graph', {
      text,
      user_id: userId,
      project_id: projectId,
      engine,
      // Omit the key entirely in auto mode: the backend detects the genre
      // from the corpus it actually receives.
      ...(genre ? { genre } : {}),
      ...(metadata && Object.keys(metadata).length ? { metadata } : {}),
    }),

  /** Poll one asynchronous synthesis job and fetch persisted TTL/HTML when done. */
  synthesisStatus: async (jobId: string, signal?: AbortSignal) => {
    const res = await apiFetch(
      `/api/synthesis-status/${encodeURIComponent(jobId)}`,
      { cache: 'no-store', ...(signal ? { signal } : {}) },
    );
    if (!res.ok) {
      let detail = '';
      try {
        const body = await res.json() as { error?: string; detail?: string };
        detail = body.error || body.detail || '';
      } catch {
        // Ignore a non-JSON error body.
      }
      const error = new Error(
        detail || `API ${res.status} on synthesis status ${jobId}`,
      ) as Error & { status?: number };
      error.status = res.status;
      throw error;
    }
    return res.json() as Promise<SynthesisStatusResponse>;
  },

  /** List persisted synthesis jobs (newest first) for the completed-run loader. */
  synthesisJobs: async (params?: {
    status?: string;
    project_id?: string;
    limit?: number;
  }) => {
    const query = new URLSearchParams();
    if (params?.status) query.set('status', params.status);
    if (params?.project_id) query.set('project_id', params.project_id);
    if (params?.limit !== undefined) query.set('limit', String(params.limit));
    const suffix = query.toString() ? `?${query.toString()}` : '';
    const res = await apiFetch(`/api/synthesis-jobs${suffix}`, {
      cache: 'no-store',
    });
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/synthesis-jobs`);
    }
    return res.json() as Promise<{ ok: boolean; jobs: SynthesisJobSummary[] }>;
  },

  triage: (text: string, signal?: AbortSignal) =>
    post<TriageResponse>('/api/triage', { text }, signal),

  /** Load this project's Obsidian workflow vault as a Vis.js graph.
   *
   *  Each agent node carries the full note body as `systemPrompt`, so the
   *  inspector needs no second request when a node is selected. Pass
   *  `experiment` to load one small-world run instead, or `topology` to load
   *  a read-only demo preview; both carry a `network` metadata block and
   *  `linkedTo` neighbour edges. */
  workflowGraph: async (
    userId: string,
    projectId: string,
    experiment?: string,
    topology?: string,
    folder?: string
  ) => {
    const query = new URLSearchParams({
      user_id: userId,
      project_id: projectId,
    });
    if (experiment) query.set('experiment', experiment);
    if (topology) query.set('topology', topology);
    if (folder) query.set('folder', folder);
    const res = await apiFetch(`/api/discourse/workflow-graph?${query}`);
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/discourse/workflow-graph`);
    }
    return (await res.json()) as WorkflowGraphResponse;
  },

  /** Candidate folders that contain persona notes for this project. */
  personaFolders: async (
    userId: string,
    projectId: string,
    signal?: AbortSignal
  ) => {
    const query = new URLSearchParams({
      user_id: userId,
      project_id: projectId,
    });
    const res = await apiFetch(`/api/discourse/persona-folders?${query}`, {
      signal,
    });
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/discourse/persona-folders`);
    }
    return (await res.json()) as PersonaFolderListResponse;
  },

  /** List the project's native Obsidian ``.canvas`` layouts.
   *
   *  The picker sends each entry's vault-relative `path` back to
   *  {@link obsidianCanvas}. A malformed canvas is one entry carrying an
   *  `error`, not a failed listing. */
  obsidianCanvases: async (
    userId: string,
    projectId: string,
    personaFolder?: string
  ) => {
    const query = new URLSearchParams({
      user_id: userId,
      project_id: projectId,
    });
    if (personaFolder) query.set('folder', personaFolder);
    const res = await apiFetch(`/api/discourse/obsidian-canvas?${query}`);
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/discourse/obsidian-canvas`);
    }
    return (await res.json()) as ObsidianCanvasListResponse;
  },

  /** Serve one parsed spatial layout by its vault-relative path. */
  obsidianCanvas: async (
    userId: string,
    projectId: string,
    canvas: string,
    personaFolder?: string
  ) => {
    const query = new URLSearchParams({
      user_id: userId,
      project_id: projectId,
      canvas,
    });
    if (personaFolder) query.set('folder', personaFolder);
    const res = await apiFetch(`/api/discourse/obsidian-canvas?${query}`);
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/discourse/obsidian-canvas`);
    }
    return (await res.json()) as ObsidianCanvasResponse;
  },

  /** Write the current agent connections as a temporary schema canvas.
   *
   *  The backend keeps only agent file cards and agent-to-agent edges and
   *  writes a marked draft under ``EXPERIMENTS/Schemas/draft-<canvas>.canvas``;
   *  it is safe to overwrite and is never a user-authored schema. */
  saveCanvasSchema: (
    userId: string,
    projectId: string,
    canvas: string,
    edges: ObsidianCanvasEdge[],
    personaFolder?: string
  ) =>
    post<CanvasSchemaResponse>('/api/discourse/canvas-schema', {
      user_id: userId,
      project_id: projectId,
      canvas,
      edges,
      ...(personaFolder ? { folder: personaFolder } : {}),
    }),

  /** Save a drawn topology as an experiment schema in one request.
   *
   *  The backend writes the temporary draft, then promotes it under
   *  ``EXPERIMENTS/Schemas`` with a deterministic name (or the name passed
   *  here). The saved schema keeps the canvas's whole agent set and must be
   *  one connected pass chain; an unconnected agent is refused by name and
   *  the draft path is still returned so the UI can show it. Repeating the
   *  call updates the same generated schema in place. */
  autoSaveCanvasSchema: (
    userId: string,
    projectId: string,
    canvas: string,
    edges: ObsidianCanvasEdge[],
    name = '',
    personaFolder?: string
  ) =>
    post<CanvasSchemaAutoResponse>('/api/discourse/canvas-schema/auto', {
      user_id: userId,
      project_id: projectId,
      canvas,
      edges,
      ...(name ? { name } : {}),
      ...(personaFolder ? { folder: personaFolder } : {}),
    }),

  /** Promote a temporary draft to a durable experiment schema.
   *
   *  The backend keeps the canvas's whole agent set under
   *  ``EXPERIMENTS/Schemas/<name>.canvas`` and refuses an unconnected agent
   *  rather than silently dropping it. A generated schema can be replaced
   *  with ``overwrite``; a hand-authored canvas with the same name is never
   *  touched. */
  saveExperimentSchema: (
    userId: string,
    projectId: string,
    draft: string,
    name: string,
    overwrite = false,
    personaFolder?: string
  ) =>
    post<CanvasSchemaSaveResponse>('/api/discourse/canvas-schema/save', {
      user_id: userId,
      project_id: projectId,
      draft,
      name,
      overwrite,
      ...(personaFolder ? { folder: personaFolder } : {}),
    }),

  /** Persist an edited persona prompt into the agent's Markdown note.
   *
   *  The note stays the single source of truth: the next chat turn re-reads
   *  it server-side, and the UI replaces its local copy with the returned
   *  `system_prompt`. Frontmatter is preserved by the backend. */
  saveAgentPrompt: (
    userId: string,
    projectId: string,
    agentId: string,
    prompt: string,
    personaFolder?: string
  ) =>
    post<SaveAgentPromptResponse>('/api/discourse/agent-prompt', {
      user_id: userId,
      project_id: projectId,
      agent_id: agentId,
      prompt,
      ...(personaFolder ? { persona_folder: personaFolder } : {}),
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
    signal?: AbortSignal,
    options: {
      deepThought?: boolean;
      reasoningDepth?: 'standard' | 'deep' | 'exhaustive';
      thinkingTier?: 'auto' | 'trivial' | 'standard' | 'deliberative';
      sessionId?: string;
      title?: string;
      personaFolder?: string;
    } = {}
  ): Promise<CanvasChatFinal> =>
    streamCanvasChat(
      {
        user_id: userId,
        project_id: projectId,
        agent_id: agentId,
        user_message: userMessage,
        history: history.map(({ role, content }) => ({ role, content })),
        ...(options.deepThought === undefined
          ? {}
          : { deep_thought: options.deepThought }),
        ...(options.reasoningDepth
          ? { reasoning_depth: options.reasoningDepth }
          : {}),
        ...(options.thinkingTier
          ? { thinking_tier: options.thinkingTier }
          : {}),
        ...(options.sessionId ? { session_id: options.sessionId } : {}),
        ...(options.title ? { title: options.title } : {}),
        ...(options.personaFolder
          ? { persona_folder: options.personaFolder }
          : {}),
      },
      handlers,
      signal
    ),

  /** Saved chat/deliberation transcripts under Verse/conversations_log. */
  listConversations: async (
    userId: string,
    projectId: string
  ): Promise<SavedConversationList> => {
    const query = new URLSearchParams({ user_id: userId,
                                       project_id: projectId });
    const res = await apiFetch(`/api/discourse/conversations?${query}`);
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/discourse/conversations`);
    }
    return res.json() as Promise<SavedConversationList>;
  },

  loadConversation: async (
    userId: string,
    projectId: string,
    name: string
  ): Promise<SavedConversationRecord> => {
    const query = new URLSearchParams({ user_id: userId,
                                       project_id: projectId, name });
    const res = await apiFetch(
      `/api/discourse/conversations/file?${query}`);
    if (!res.ok) {
      throw new Error(`API ${res.status} on conversations/file`);
    }
    return res.json() as Promise<SavedConversationRecord>;
  },

  saveConversation: (
    payload: Record<string, unknown>
  ): Promise<{ ok: boolean; json: string; markdown: string;
                conversation_id: string; turns: number; error?: string }> =>
    post('/api/discourse/conversations/save', payload),

  /** A browser-downloadable URL for one saved `.json` or `.md` file. */
  conversationFileUrl: (
    userId: string,
    projectId: string,
    name: string
  ): string => {
    const query = new URLSearchParams({ user_id: userId,
                                       project_id: projectId, name });
    return apiUrl(`/api/discourse/conversations/file?${query}`);
  },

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

  /** Start a deliberation and read its §11.1 events as they commit.
   *
   * The response is newline-delimited JSON: `start`, `turn_start`, one `turn`
   * and `observations` pair per scheme turn, then exactly one `final`
   * envelope, which is retained and returned. A request refused before a run
   * exists arrives the same way with `ok: false`, so the monitor has one
   * parser and one error path. Aborting `signal` detaches the reader; the
   * server then applies the run's `on_disconnect` policy. */
  startDeliberation: (
    userId: string,
    projectId: string,
    request: DeliberationRequest,
    handlers: DeliberationHandlers,
    signal?: AbortSignal,
    personaFolder?: string
  ): Promise<DeliberationFinal> =>
    streamDeliberation(
      {
        user_id: userId,
        project_id: projectId,
        ...request,
        ...(personaFolder ? { folder: personaFolder } : {}),
      },
      handlers,
      signal
    ),

  /** Ask a live run to stop at its next checkpoint.
   *
   * The engine emits its `stopped` final envelope while the client is still
   * reading; an unknown or already finished run answers `ok: false` with
   * `status: "not-running"`. */
  cancelDeliberation: (runId: string) =>
    post<{ ok: boolean; run_id: string; status: string }>(
      `/api/discourse/deliberation/${encodeURIComponent(runId)}/cancel`,
      {}
    ),

  /** Resolve the roster and turn plan before a run exists.
   *
   * The body carries the same fields as a run; `topic` may be empty because a
   * preview writes nothing. A refusal is `ok: false` with the server's error,
   * not an HTTP failure, so Start stays available. */
  previewDeliberation: (
    userId: string,
    projectId: string,
    request: DeliberationRequest,
    signal?: AbortSignal,
    personaFolder?: string,
  ) =>
    post<DeliberationPreview>('/api/discourse/deliberation/preview', {
      user_id: userId,
      project_id: projectId,
      ...request,
      ...(personaFolder ? { folder: personaFolder } : {}),
    }, signal),

  /** Read one persona note: metadata plus the editable system prompt. */
  getAgentNote: async (
    userId: string,
    projectId: string,
    agentId: string,
    personaFolder?: string
  ) => {
    const query = new URLSearchParams({
      user_id: userId,
      project_id: projectId,
      agent_id: agentId,
    });
    if (personaFolder) query.set('persona_folder', personaFolder);
    const res = await apiFetch(`/api/discourse/agent-note?${query}`);
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/discourse/agent-note`);
    }
    return (await res.json()) as AgentNoteResponse;
  },

  /** Save the persona note's body and the three metadata keys the editor
   *  owns.
   *
   * The note stays the source of truth and the save applies to the next run;
   * a refusal is `ok: false` data with the previous note left intact. */
  saveAgentNote: (
    userId: string,
    projectId: string,
    request: AgentNoteSaveRequest
  ) =>
    post<AgentNoteResponse>('/api/discourse/agent-note', {
      user_id: userId,
      project_id: projectId,
      ...request,
    }),

  /** List the runs whose roster includes this agent, newest first.
   *
   * The private-log dashboard uses this to find a real run folder without
   * asking the user to type one; an empty list means the agent has never
   * taken part in a saved run in this project. */
  listDeliberationRuns: async (
    userId: string,
    projectId: string,
    agentId: string,
    personaFolder?: string
  ) => {
    const query = new URLSearchParams({
      user_id: userId,
      project_id: projectId,
      agent_id: agentId,
    });
    if (personaFolder) query.set('folder', personaFolder);
    const res = await apiFetch(`/api/discourse/deliberation/runs?${query}`);
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/discourse/deliberation/runs`);
    }
    return (await res.json()) as DeliberationRunsResponse;
  },

  /** List every saved deliberation run in the project, newest first.
   *
   * This is the log browser's project-wide source; unlike
   * `listDeliberationRuns` it is not scoped to one observer. */
  listDeliberationDebateRuns: async (
    userId: string,
    projectId: string,
    personaFolder?: string
  ) => {
    const query = new URLSearchParams({
      user_id: userId,
      project_id: projectId,
    });
    if (personaFolder) query.set('folder', personaFolder);
    const res = await apiFetch(
      `/api/discourse/deliberation/debate-runs?${query}`);
    if (!res.ok) {
      throw new Error(
        `API ${res.status} on /api/discourse/deliberation/debate-runs`);
    }
    return (await res.json()) as DebateRunsResponse;
  },

  /** Read one saved deliberation run in the experiment-log detail shape.
   *
   * `runDir` is the vault-relative handle from the list; the server builds a
   * local snapshot on first read when the run predates snapshot persistence. */
  getDeliberationDebateRun: async (
    userId: string,
    projectId: string,
    runDir: string,
    personaFolder?: string
  ) => {
    const query = new URLSearchParams({
      user_id: userId,
      project_id: projectId,
      run_dir: runDir,
    });
    if (personaFolder) query.set('folder', personaFolder);
    const res = await apiFetch(
      `/api/discourse/deliberation/debate-run?${query}`);
    if (!res.ok) {
      throw new Error(
        `API ${res.status} on /api/discourse/deliberation/debate-run`);
    }
    return (await res.json()) as ExperimentLogDetail;
  },

  /** Read one agent's private log for a run folder from the `start` event.
   *
   * `runDir` is the vault-relative handle, never a host path. While a live
   * run has logged nothing yet the body is `ok: true` with `pending: true`;
   * a refused read is `ok: false` data, not an exception. */
  getPersonalLog: async (
    userId: string,
    projectId: string,
    runDir: string,
    agentId: string,
    personaFolder?: string
  ) => {
    const query = new URLSearchParams({
      user_id: userId,
      project_id: projectId,
      run_dir: runDir,
      agent_id: agentId,
    });
    if (personaFolder) query.set('folder', personaFolder);
    const res = await apiFetch(
      `/api/discourse/deliberation/personal-log?${query}`
    );
    if (!res.ok) {
      throw new Error(
        `API ${res.status} on /api/discourse/deliberation/personal-log`
      );
    }
    return (await res.json()) as PersonalLogResponse;
  },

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
    const res = await apiFetch(path, { method: 'POST', body: form, signal });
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
  sparqlAssistantExamples: async (signal?: AbortSignal) => {
    const res = await apiFetch(
      '/api/sparql/assistant/examples',
      signal ? { signal } : undefined,
    );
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
      const res = await apiFetch(`/api/jobs/${jobId}`, {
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
    const res = await apiFetch(`/api/jobs/${jobId}/control`, {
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
    opts: {
      language?: string;
      /** Whisper checkpoint for audio uploads (`large-v3` by default). */
      model?: string;
      ocrMode?: string;
      userId: string;
      projectId: string;
    }
  ): Promise<IngestResponse> => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('mode', mode);
    fd.append('language', opts.language ?? 'Auto-Detect');
    if (opts.model) fd.append('model', opts.model);
    fd.append('ocr_mode', opts.ocrMode ?? 'Original');
    fd.append('user_id', opts.userId);
    fd.append('project_id', opts.projectId);
    const res = await apiFetch('/api/ingest/upload', { method: 'POST', body: fd });
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/ingest/upload`);
    }
    return res.json() as Promise<IngestResponse>;
  },

  login: (username: string, password: string) =>
    post<AuthResponse>('/api/auth', { action: 'login', username, password }),

  register: (username: string, password: string) =>
    post<AuthResponse>('/api/auth', { action: 'register', username, password }),

  /** Validate the stored bearer session and return its identity. */
  me: async () => {
    const res = await apiFetch('/api/auth/me');
    if (!res.ok) throw new Error(`API ${res.status} on /api/auth/me`);
    return (await res.json()) as { ok: boolean; username: string; projects: string[] };
  },

  projects: (userId: string, signal?: AbortSignal) =>
    post<{ ok: boolean; projects: string[] }>('/api/projects', {
      user_id: userId,
      action: 'list',
    }, signal),

  createProject: (userId: string, projectName: string) =>
    post<{ ok: boolean; message: string; projects: string[] }>('/api/projects', {
      user_id: userId,
      action: 'create',
      project_name: projectName,
    }),

  files: async (
    userId: string,
    projectId: string,
    relPath = '',
    signal?: AbortSignal,
  ) => {
    const res = await apiFetch(
      `/api/files?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}` +
        `&rel_path=${encodeURIComponent(relPath)}`,
      signal ? { signal } : undefined,
    );
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/files`);
    }
    return res.json() as Promise<{ ok: boolean; columns: string[]; rows: (string | number)[][] }>;
  },

  /** Create (or overwrite, with `overwrite`) a UTF-8 text file in the sandbox. */
  writeFile: async (
    userId: string,
    projectId: string,
    relPath: string,
    content = '',
    overwrite = false,
  ) => {
    const res = await post<SandboxFileMutationResponse>('/api/files/write', {
      user_id: userId,
      project_id: projectId,
      rel_path: relPath,
      content,
      overwrite,
    });
    return res;
  },

  /** Create a folder (parents included) inside the project sandbox. */
  makeDirectory: (userId: string, projectId: string, relPath: string) =>
    post<SandboxFileMutationResponse>('/api/files/mkdir', {
      user_id: userId,
      project_id: projectId,
      rel_path: relPath,
    }),

  /** Delete a file or folder (recursively) inside the project sandbox. */
  deleteFile: (userId: string, projectId: string, relPath: string) =>
    post<SandboxFileMutationResponse>('/api/files/delete', {
      user_id: userId,
      project_id: projectId,
      rel_path: relPath,
    }),

  /** Attachment link for one sandbox file (traversal-guarded server-side). */
  downloadUrl: (userId: string, projectId: string, relPath: string) =>
    apiUrl(
      `/api/files/download?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}` +
        `&rel_path=${encodeURIComponent(relPath)}`
    ),

  /** Attachment link packing a sandbox folder (a playlist) into one ZIP. */
  downloadZipUrl: (userId: string, projectId: string, relPath: string) =>
    apiUrl(
      `/api/files/download_zip?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}` +
        `&rel_path=${encodeURIComponent(relPath)}`
    ),

  /** Read a text file from inside the project sandbox (traversal-guarded). */
  readFile: async (userId: string, projectId: string, relPath: string) => {
    const res = await apiFetch(
      `/api/files/read?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}` +
        `&rel_path=${encodeURIComponent(relPath)}`
    );
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/files/read`);
    }
    return res.json() as Promise<ReadFileResponse>;
  },

  /** List one directory of the user's database folder (read-only). */
  userFiles: async (userId: string, relPath = '', signal?: AbortSignal) => {
    const res = await apiFetch(
      `/api/user/files?user_id=${encodeURIComponent(userId)}` +
        `&rel_path=${encodeURIComponent(relPath)}`,
      signal ? { signal } : undefined,
    );
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/user/files`);
    }
    return res.json() as Promise<UserFileListResponse>;
  },

  /** Preview a text file inside the user's database folder. */
  readUserFile: async (
    userId: string,
    relPath: string,
    signal?: AbortSignal,
  ) => {
    const res = await apiFetch(
      `/api/user/files/read?user_id=${encodeURIComponent(userId)}` +
        `&rel_path=${encodeURIComponent(relPath)}`,
      signal ? { signal } : undefined,
    );
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/user/files/read`);
    }
    return res.json() as Promise<UserFileReadResponse>;
  },

  /** Attachment link for one read-only user-database file. */
  userFileDownloadUrl: (userId: string, relPath: string) =>
    apiUrl(
      `/api/user/files/download?user_id=${encodeURIComponent(userId)}` +
        `&rel_path=${encodeURIComponent(relPath)}`
    ),

  /** State, quota and repositories of the signed-in user's Verse safe. */
  verseInfo: async (signal?: AbortSignal) => {
    const res = await apiFetch(
      '/api/user/verse', signal ? { signal } : undefined);
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/user/verse`);
    }
    return (await res.json()) as VerseInfoResponse;
  },

  /** Upload files/folders into the Verse safe preserving relative paths. */
  uploadVerse: async (
    files: File[],
    paths: string[],
    options: { destination?: string; overwrite?: boolean } = {},
    signal?: AbortSignal,
  ): Promise<VerseUploadResponse> => {
    const form = new FormData();
    files.forEach((file, index) => {
      form.append('files', file, file.name);
      form.append('paths', paths[index] ?? file.name);
    });
    if (options.destination) form.append('destination', options.destination);
    if (options.overwrite !== undefined) {
      form.append('overwrite', options.overwrite ? 'true' : 'false');
    }
    const res = await apiFetch('/api/user/verse/upload', {
      method: 'POST',
      body: form,
      timeoutMs: 0,
      ...(signal ? { signal } : {}),
    });
    let payload: VerseUploadResponse;
    try {
      payload = (await res.json()) as VerseUploadResponse;
    } catch {
      return {
        ok: false,
        error: `API ${res.status} on /api/user/verse/upload`,
      };
    }
    if (!res.ok && payload.ok !== false) {
      return {
        ok: false,
        error: `API ${res.status} on /api/user/verse/upload`,
      };
    }
    return payload;
  },

  /** Set (or clear with null) the active agents repository inside the safe. */
  setVerseRepository: (repository: string | null) =>
    post<VerseMutationResponse>('/api/user/verse/repository', { repository }),

  /** Create a folder inside the Verse safe. */
  makeVerseDir: (relPath: string) =>
    post<VerseMutationResponse>('/api/user/verse/mkdir', { rel_path: relPath }),

  /** Delete a file or folder inside the Verse safe. */
  deleteVerseEntry: (relPath: string) =>
    post<VerseMutationResponse>('/api/user/verse/delete', { rel_path: relPath }),

  /** Corpus-wide parliamentary search (Phase 1 backend endpoint). */
  searchSpeeches: (request: CorpusSearchRequest) =>
    post<CorpusSearchResponse>('/api/search/speeches', request),

  /** Available party facets for the party filter. */
  searchFacets: async (userId: string, projectId: string) => {
    const query = new URLSearchParams({
      user_id: userId,
      project_id: projectId,
    });
    const res = await apiFetch(`/api/search/facets?${query}`);
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/search/facets`);
    }
    return res.json() as Promise<{
      ok: boolean;
      error?: string;
      facets?: CorpusSearchResponse['facets'];
    }>;
  },

  /** Full speech and neighbouring turns for the selected search hit. */
  searchSpeechDetail: async (
    userId: string,
    projectId: string,
    speechId: string,
    terms: string[] = [],
  ) => {
    const query = new URLSearchParams({
      user_id: userId,
      project_id: projectId,
    });
    terms.forEach(term => query.append('terms', term));
    const res = await apiFetch(
      `/api/search/speeches/${encodeURIComponent(speechId)}?${query}`
    );
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/search/speeches/${speechId}`);
    }
    return res.json() as Promise<CorpusSpeechDetail>;
  },

  /** NER + stylometry for an explicit set of Screen-2 speeches. */
  inspectSpeechNlp: (
    request: NlpAnalysisRequest
  ) =>
    post<NlpAnalysisBundle>('/api/search/nlp/inspect', request),

  /** Search one persona's memory for a topic slice, then analyse it. */
  analyzeQuerySliceNlp: (
    request: NlpAnalysisRequest
  ) =>
    post<NlpAnalysisBundle>('/api/search/nlp/slice', request),

  /** Compare the same topic slice across two or more speakers. */
  compareSpeakersNlp: (
    request: NlpAnalysisRequest
  ) =>
    post<NlpAnalysisBundle>('/api/search/nlp/compare', request),

  /** Unified retrieval + NLP analysis for the consolidated workbench. */
  queryAndAnalyze: (request: WorkbenchRequest) =>
    post<WorkbenchResponse>('/api/nlp/query-and-analyze', request),

  /** Cached template query that populates the workbench on first view. */
  workbenchTemplate: async () => {
    const res = await apiFetch('/api/nlp/workbench/template', { cache: 'no-store' });
    if (!res.ok) {
      throw new Error(`API ${res.status} on /api/nlp/workbench/template`);
    }
    return (await res.json()) as WorkbenchTemplateResponse;
  },

  /** Hydrate one summary row into its full annotated transcript. */
  hydrateWorkbenchSpeech: (request: {
    user_id: string;
    project_id: string;
    speech_id: string;
    query?: string;
    agent_id?: string;
    terms?: string[];
    analyze?: boolean;
  }) =>
    post<{ ok: boolean; error?: string; active_speech?: WorkbenchActiveSpeech }>(
      '/api/nlp/hydrate',
      request,
    ),

  /** Complete parliamentary record as an ODT download. */
  exportSpeechOdt: async (request: {
    user_id: string;
    project_id: string;
    speech_id: string;
    query?: string;
    agent_id?: string;
  }) => {
    const response = await apiFetch('/api/nlp/export/odt', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    if (!response.ok) {
      let message = `API ${response.status} on /api/nlp/export/odt`;
      try {
        const payload = await response.json() as { error?: string };
        if (payload.error) message = payload.error;
      } catch {
        // Keep the HTTP status if the body is not JSON.
      }
      throw new Error(message);
    }
    return response.blob();
  },

  /** Stream a turn from a domain sub-agent (default: gini_chat_analyst). */
  subagentStream: (
    message: string,
    userId: string,
    projectId: string,
    history: Array<{ role: string; content: string }>,
    context: AgentRequestContext,
    handlers: AgentStreamHandlers = {},
    signal?: AbortSignal
  ): Promise<AgentStreamFinal> =>
    streamAgent(
      '/api/agent/stream',
      agentPayload(message, userId, projectId, history, context),
      handlers,
      signal
    ),

  getKeys: async (userId: string, signal?: AbortSignal) => {
    const res = await apiFetch(
      `/api/keys?user_id=${encodeURIComponent(userId)}`,
      signal ? { signal } : undefined,
    );
    if (!res.ok) throw new Error(`API ${res.status} on /api/keys`);
    return res.json() as Promise<{
      ok: boolean;
      keys: { [name: string]: string };
      provider: string;
    }>;
  },

  saveKeys: (
    userId: string,
    keys: { llm?: string; deepseek?: string; hf?: string; brave?: string },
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

  /** List the experiment scenarios and schema canvases in the vault. */
  getExperimentOptions: (
    userId: string,
    projectId: string,
    signal?: AbortSignal,
    personaFolder?: string,
  ) => {
    const query = new URLSearchParams({
      user_id: userId,
      project_id: projectId,
    });
    if (personaFolder) query.set('folder', personaFolder);
    return apiFetch(
      `/api/discourse/experiments/options?${query}`,
      signal ? { signal } : undefined,
    ).then(r => r.json()) as Promise<ExperimentOptionsResponse>;
  },

  /** The cast and pass chain of one schema canvas, without a scenario. */
  getExperimentSchema: (
    userId: string,
    projectId: string,
    schema: string,
    signal?: AbortSignal,
    personaFolder?: string,
  ) => {
    const query = new URLSearchParams({
      user_id: userId,
      project_id: projectId,
      schema,
    });
    if (personaFolder) query.set('folder', personaFolder);
    return apiFetch(
      `/api/discourse/experiments/schema?${query}`,
      signal ? { signal } : undefined,
    ).then(r => r.json()) as Promise<ExperimentSchemaDetailResponse>;
  },

  /** List the vault's small-world runs, newest first. */
  listNetworkExperiments: (
    userId: string,
    projectId: string,
    personaFolder?: string,
  ) =>
    apiFetch(
      `/api/discourse/experiments/networks?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}${personaFolder ? `&folder=${encodeURIComponent(personaFolder)}` : ''}`
    ).then(r => r.json()) as Promise<{
    ok: boolean;
    error?: string;
    networks: ExperimentNetworkSummary[];
  }>,

  /** List the four demonstration topologies and their default scenarios. */
  listTopologyDemos: (
    userId: string,
    projectId: string,
    personaFolder?: string,
  ) =>
    apiFetch(
      `/api/discourse/experiments/topologies?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}${personaFolder ? `&folder=${encodeURIComponent(personaFolder)}` : ''}`
    ).then(r => r.json()) as Promise<{
    ok: boolean;
    error?: string;
    topologies: TopologyDemoSummary[];
  }>,

  /** Build and write one topology run from the setup form. */
  createNetworkExperiment: (
    userId: string,
    projectId: string,
    request: CreateNetworkExperimentRequest,
    personaFolder?: string
  ) =>
    post<CreateNetworkExperimentResponse>(
      '/api/discourse/experiments/network',
      {
        user_id: userId,
        project_id: projectId,
        ...request,
        ...(personaFolder ? { folder: personaFolder } : {}),
      }
    ),

  /** Start a live diffusion and read real passages plus live Apopsis. */
  startNetworkDiffusion: (
    userId: string,
    projectId: string,
    request: NetworkDiffusionRequest,
    handlers: NetworkDiffusionHandlers,
    signal?: AbortSignal,
    personaFolder?: string
  ): Promise<NetworkDiffusionFinal> =>
    streamNetworkDiffusion(
      {
        user_id: userId,
        project_id: projectId,
        ...request,
        ...(personaFolder ? { folder: personaFolder } : {}),
      },
      handlers,
      signal
    ),

  /** Validate the scenario/schema pair and describe the pass chain. */
  previewExperiment: (
    userId: string,
    projectId: string,
    request: { scenario: string; schema?: string; max_chars?: number },
    signal?: AbortSignal,
    personaFolder?: string,
  ) =>
    apiFetch(
      `/api/discourse/experiments/preview?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}&scenario=${encodeURIComponent(request.scenario)}&schema=${encodeURIComponent(request.schema ?? '')}&max_chars=${request.max_chars ?? 0}${personaFolder ? `&folder=${encodeURIComponent(personaFolder)}` : ''}`,
      signal ? { signal } : undefined,
    ).then(r => r.json()) as Promise<ExperimentPreview>,

  /** Write the derived overview canvas for the selected pair. */
  createExperimentOverview: (
    userId: string,
    projectId: string,
    request: { scenario: string; schema?: string; max_chars?: number },
    personaFolder?: string
  ) =>
    post<{ ok: boolean; error?: string; path?: string }>(
      '/api/discourse/experiments/overview',
      {
        user_id: userId,
        project_id: projectId,
        ...request,
        ...(personaFolder ? { folder: personaFolder } : {}),
      }
    ),

  /** Write an ad-hoc scenario note from topic, cast and schema. */
  createExperimentScenario: (
    userId: string,
    projectId: string,
    request: {
      topic: string;
      schema: string;
      cast: string[];
      max_chars?: number;
    },
    personaFolder?: string
  ) =>
    post<{ ok: boolean; error?: string; path?: string }>(
      '/api/discourse/experiments/scenario',
      {
        user_id: userId,
        project_id: projectId,
        ...request,
        ...(personaFolder ? { folder: personaFolder } : {}),
      }
    ),

  /** Write the vault binding note for one library-only agent. */
  bindExperimentAgent: (
    userId: string,
    projectId: string,
    agentId: string,
    schema?: string,
    personaFolder?: string
  ) =>
    post<{ ok: boolean; error?: string; path?: string }>(
      '/api/discourse/experiments/agents/bind',
      {
        user_id: userId,
        project_id: projectId,
        agent_id: agentId,
        ...(schema ? { schema } : {}),
        ...(personaFolder ? { folder: personaFolder } : {}),
      }
    ),

  /** Start one lap and read its events as they commit. */
  startExperiment: (
    userId: string,
    projectId: string,
    request: {
      scenario: string;
      schema?: string;
      max_chars?: number;
      deep_thought?: boolean;
      reasoning_depth?: 'standard' | 'deep' | 'exhaustive';
      thinking_tier?: 'auto' | 'trivial' | 'standard' | 'deliberative';
      allow_system1_fatigue?: boolean;
      measure_attitudes?: boolean;
      attitude_axes?: ExperimentLikertAxis[];
    },
    handlers: ExperimentHandlers = {},
    signal?: AbortSignal,
    personaFolder?: string
  ): Promise<ExperimentFinal> =>
    streamExperiment(
      {
        user_id: userId,
        project_id: projectId,
        ...request,
        ...(personaFolder ? { folder: personaFolder } : {}),
      },
      handlers,
      signal
    ),

  /** Ask a live experiment to stop at its next boundary. */
  cancelExperiment: (runId: string) =>
    post<{ ok: boolean; run_id: string; status: string }>(
      `/api/discourse/experiments/${encodeURIComponent(runId)}/cancel`,
      {}
    ),

  /** Every experiment log, newest run first. */
  listExperimentLogs: (
    userId: string,
    projectId: string,
    personaFolder?: string,
  ) =>
    apiFetch(
      `/api/discourse/experiments/logs?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}${personaFolder ? `&folder=${encodeURIComponent(personaFolder)}` : ''}`
    ).then(r => r.json()) as Promise<{
    ok: boolean;
    error?: string;
    logs: ExperimentLogSummary[];
  }>,

  /** One experiment log's raw Markdown plus its parsed runs. */
  getExperimentLog: (
    userId: string,
    projectId: string,
    path: string,
    personaFolder?: string,
  ) =>
    apiFetch(
      `/api/discourse/experiments/log?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}&path=${encodeURIComponent(path)}${personaFolder ? `&folder=${encodeURIComponent(personaFolder)}` : ''}`
    ).then(r => r.json()) as Promise<ExperimentLogDetail>,

  /** Every branching report under this project, newest first. */
  listExperimentReports: (userId: string, projectId: string) =>
    apiFetch(
      `/api/discourse/experiments/reports?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}`
    ).then(r => r.json()) as Promise<{
    ok: boolean;
    error?: string;
    reports: ExperimentReportSummary[];
  }>,

  /** One branching report's parsed JSON. `path` comes from the listing. */
  getExperimentReport: (userId: string, projectId: string, path: string) =>
    apiFetch(
      `/api/discourse/experiments/report?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}&path=${encodeURIComponent(path)}`
    ).then(r => r.json()) as Promise<{
    ok: boolean;
    error?: string;
    path?: string;
    report?: ExperimentReport;
  }>,

  agentTools: () =>
    apiFetch('/api/agent/tools').then(r => r.json()) as Promise<{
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

  /** Local per-boot telemetry runs + the retention verdict. */
  telemetryRuns: (signal?: AbortSignal) =>
    apiFetch(
      '/api/telemetry/runs',
      signal ? { signal } : undefined,
    ).then(r => r.json()) as Promise<{
      ok: boolean;
      error?: string;
      active_run_id?: string | null;
      runs: TelemetryRunSummary[];
      retention?: TelemetryRetentionStatus;
    }>,

  /** Newest-first events for one run and subsystem (or all). */
  telemetryEvents: (runId: string, subsystem: string, limit = 200,
                    query = '', signal?: AbortSignal) => {
    const params = new URLSearchParams({
      run_id: runId,
      subsystem,
      limit: String(limit),
      query,
    });
    return apiFetch(
      `/api/telemetry/events?${params}`,
      signal ? { signal } : undefined,
    ).then(r => r.json()) as Promise<{
      ok: boolean;
      error?: string;
      run_id?: string | null;
      events: TelemetryEventRecord[];
    }>;
  },

  /** Append a research note/tag row to the active run. */
  telemetryNote: (note: string, tags: string[] = []) =>
    post<{ ok: boolean; error?: string; record?: TelemetryEventRecord }>(
      '/api/telemetry/notes', { note, tags }),

  /** Delete explicitly named runs (the UI asks for confirmation first). */
  telemetryDelete: (runIds: string[]) =>
    post<{
      ok: boolean;
      error?: string;
      deleted?: string[];
      errors?: Record<string, string>;
      freed_bytes?: number;
    }>('/api/telemetry/delete', { run_ids: runIds }),

  /** Delete every run older than 20 days (only after a confirmed alert). */
  telemetryDeleteExpired: () =>
    post<{
      ok: boolean;
      error?: string;
      deleted?: string[];
      errors?: Record<string, string>;
      freed_bytes?: number;
    }>('/api/telemetry/delete', { all_expired: true }),

  /** Gzip closed runs to reclaim disk space. */
  telemetryCompress: (minAgeDays = 7) =>
    post<{
      ok: boolean;
      error?: string;
      compressed?: string[];
      errors?: Record<string, string>;
      saved_bytes?: number;
    }>('/api/telemetry/compress', { min_age_days: minAgeDays }),

  /** Download URL for one run/stream as JSON Lines. */
  telemetryExportUrl: (runId: string, subsystem: string) =>
    apiUrl(`/api/telemetry/export?run_id=${encodeURIComponent(runId)}&subsystem=${encodeURIComponent(subsystem)}`),
};
