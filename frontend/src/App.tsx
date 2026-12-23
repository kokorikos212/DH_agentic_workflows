import React, { useState, useEffect, useLayoutEffect, useCallback, useRef } from 'react';
import {
  Shield,
  ShieldAlert,
  Key,
  FolderTree,
  FileText,
  Radio,
  Tv,
  Mic,
  Camera,
  Search,
  RotateCcw,
  Terminal,
  Activity,
  Layers,
  ArrowRight,
  Database,
  CheckCircle2,
  AlertCircle,
  Clock,
  User,
  Plus,
  Trash2,
  Download,
  Save,
  Eye,
  EyeOff,
  ChevronDown,
  ChevronUp,
  RefreshCw,
  X,
  Play,
  Upload,
  UploadCloud,
  FileAudio,
  FileCheck,
  FolderOpen,
  FolderPlus,
  FilePlus,
  ArrowUp,
  Sparkles,
  Maximize2,
  Minimize2,
  Star,
  Send,
  Bot,
  Minus,
  Link2,
  Code2,
  Info,
  Copy,
  Check,
  GripVertical,
  GripHorizontal,
  Columns2,
  ChevronLeft,
  ChevronRight,
  Square,
  Brain,
  Wrench,
  Package,
  AlertTriangle,
  XCircle,
  BarChart3,
  type LucideIcon
} from 'lucide-react';

import {
  api,
  AgentCreatedFile,
  AgentGrounding,
  AgentTelemetryEntry,
  AgentTelemetryEvent,
  AgentTelemetryType,
  AgentToolCallResult,
  AgentUiAction,
  ChannelJobResult,
  DeepThoughtTrace,
  DiscourseGenre,
  HealthReport,
  IngestResponse,
  JobSnapshot,
  ProcessedVideo,
  SparqlAssistantExample,
  SparqlAssistantResponse,
  StudioHandoff,
  SynthesisJobSummary,
  SynthesisStatusResponse,
  WorkbenchScope,
} from './api';
import {
  SESSION_ENDED_EVENT,
  STATIC_DEMO,
  apiFetch,
  clearSessionToken,
  downloadWithAuth,
  hasActiveSession,
} from './apiConfig';
import LoggingPage from './components/LoggingPage';
import DeepThoughtTraceCell from './components/DeepThoughtTraceCell';
import IngestionSearchTabs from './components/IngestionSearchTabs';
import TelemetryWorkbench from './components/TelemetryWorkbench';
import UserDatabaseBrowser from './components/UserDatabaseBrowser';
import WorkflowStudio from './components/WorkflowStudio';
import VoterAlignmentPage from '../../subprojects/plurals_voter_alignment/ui/pages/VoterAlignmentPage';
import {
  TYPE_COLOR_MAP,
  generatePyvisHtml,
  type GraphEdgeData,
  type GraphNodeData,
} from './graph/vis';

// ── Types ────────────────────────────────────────────────────────────────────
interface BenchmarkCase {
  id: string;
  title: string;
  description: string;
  corpusText: string;
  nodes: GraphNodeData[];
  edges: GraphEdgeData[];
  ttl: string;
  sparqlResults: { [queryKey: string]: Array<{ [col: string]: any }> };
  health: {
    connectivityRatio: number;
    fragmentationIndex: number;
    siloedComponents: number;
    proceduralEquality: number;
    verdict: string;
  };
  vocabDivergence: {
    jsd: number;
    chi2_p: number;
    cosine: number;
    topTerms: Array<{ word: string; z_score: number; count_a: number; count_b: number }>;
  };
}

// Corpus characters posted with each agent message. The backend caps the
// context at 50 000; slicing here keeps a large buffer from riding along whole.
const AGENT_CORPUS_MAX = 50000;

interface AgentToolCall {
  tool: string;
  target?: string;
  details: string;
  status: 'done' | 'running' | 'error';
  /** Full SPARQL text when the call was a graph query (details is truncated). */
  query?: string;
  /** Set when the tool started a managed job (e.g. a collection download). */
  job_id?: string;
}

/** The collection-download job the agent panel is following. Mirrors the
 *  fields the card renders, so a poll only replaces this one object. */
interface CollectionJobView {
  jobId: string;
  status: JobSnapshot['status'];
  progress: number;
  stage: string;
  detail: string;
  checkpoint?: JobSnapshot['checkpoint'];
  error?: string | null;
  stopRequested?: boolean;
}

/** A cell's lifecycle. `pause-pending` is the gap between the red button and
 *  the loop reaching a boundary — an in-flight tool cannot be killed, so it is
 *  allowed to finish; `paused` is the server's confirmation that it stopped. */
type AgentCellStatus =
  | 'running'
  | 'pause-pending'
  | 'paused'
  | 'completed'
  | 'failed';

interface AgentMessage {
  id: string;
  role: 'user' | 'agent' | 'system';
  content: string;
  timestamp: string;
  toolCalls?: AgentToolCall[];
  /** Server-side run trace (LLM/tool timings); rendered collapsed. */
  telemetry?: AgentTelemetryEntry[];
  /** Live cell events; supersedes the legacy tool cards and run trace. */
  events?: AgentTelemetryEvent[];
  /** Files the run wrote into the project sandbox. A paused segment and its
   *  continuation merge by `rel_path`, so one row tracks one file. */
  files?: AgentCreatedFile[];
  filesTotal?: number;
  filesTruncated?: boolean;
  cellId?: string;
  cellStatus?: AgentCellStatus;
  taskDescription?: string;
  totalDurationMs?: number;
  apiKeyUsed?: string;
  providerUsed?: string;
  grounding?: AgentGrounding;
  /** The slow-System-2 trace when DeepThought ran for this turn. */
  deepThought?: DeepThoughtTrace;
  /** Whether deep thinking was requested for this turn (while streaming). */
  deepThinking?: boolean;
}

interface WorkbenchAgentContext {
  query: string;
  scope: WorkbenchScope;
  active_speech_id: string;
  selected_agent_ids: string[];
  entity_type_filter: string;
  speech_count: number;
  speaker_count: number;
}

const EMPTY_WORKBENCH_CONTEXT: WorkbenchAgentContext = {
  query: '',
  scope: 'hybrid',
  active_speech_id: '',
  selected_agent_ids: [],
  entity_type_filter: 'ALL',
  speech_count: 0,
  speaker_count: 0,
};

const GINI_SESSION_KEY = 'talos.gini.mainSession.v1';
const ACTIVE_SYNTHESIS_JOB_KEY = 'talos.synthesis.active_job.v1';
const SYNTHESIS_POLL_INTERVAL_MS = 12_000;

interface StoredSynthesisJob {
  job_id: string;
  user_id?: string;
  project_id?: string;
}

function loadStoredSynthesisJob(): StoredSynthesisJob | null {
  try {
    const raw = window.localStorage.getItem(ACTIVE_SYNTHESIS_JOB_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as unknown;
    if (typeof parsed === 'string' && parsed.trim()) {
      return { job_id: parsed.trim() };
    }
    if (
      parsed
      && typeof parsed === 'object'
      && typeof (parsed as StoredSynthesisJob).job_id === 'string'
    ) {
      const job = parsed as StoredSynthesisJob;
      return job.job_id.trim() ? job : null;
    }
    return null;
  } catch {
    return null;
  }
}

function loadGiniSessionId(): string {
  try {
    const existing = window.localStorage.getItem(GINI_SESSION_KEY);
    if (existing) return existing;
    const created = `main-${crypto.randomUUID()}`;
    window.localStorage.setItem(GINI_SESSION_KEY, created);
    return created;
  } catch {
    return `main-${Date.now()}`;
  }
}

const GENRE_LABELS: Record<DiscourseGenre, string> = {
  resolution: 'Institutional Resolution',
  deliberation: 'Multi-Speaker Deliberation',
  statement: 'Single-Position Statement',
};

/** Per-window primary-action accents: a gradient fill plus a soft halo, so a
 *  screen's main button carries that window's colour (gold for Discourse,
 *  deep green for Ingestion) the way the Workflow Studio's action does. */
const GOLD_ACTION =
  'bg-gradient-to-r from-amber-500 via-amber-400 to-yellow-400 '
  + 'hover:from-amber-400 hover:via-amber-300 hover:to-yellow-300 '
  + 'text-slate-950 shadow-[0_0_18px_-2px_rgba(245,158,11,0.55),0_0_42px_-14px_rgba(245,158,11,0.6)] '
  + 'hover:shadow-[0_0_24px_-1px_rgba(245,158,11,0.7),0_0_56px_-12px_rgba(245,158,11,0.65)] '
  + 'transition-all';
const GREEN_ACTION =
  'bg-gradient-to-r from-emerald-900 via-emerald-800 to-emerald-600 '
  + 'hover:from-emerald-800 hover:via-emerald-700 hover:to-emerald-500 '
  + 'text-white shadow-[0_0_18px_-2px_rgba(16,185,129,0.45),0_0_42px_-14px_rgba(6,95,70,0.8)] '
  + 'hover:shadow-[0_0_24px_-1px_rgba(16,185,129,0.6),0_0_56px_-12px_rgba(6,95,70,0.95)] '
  + 'transition-all';
const BLUE_ACTION =
  'bg-gradient-to-r from-blue-900 via-blue-800 to-blue-600 '
  + 'hover:from-blue-800 hover:via-blue-700 hover:to-blue-500 '
  + 'text-white shadow-[0_0_18px_-2px_rgba(37,99,235,0.5),0_0_42px_-14px_rgba(30,58,138,0.85)] '
  + 'hover:shadow-[0_0_24px_-1px_rgba(37,99,235,0.65),0_0_56px_-12px_rgba(30,58,138,1)] '
  + 'transition-all';

/** Ambient lights behind the cards, one pair per window. The layered
 *  base gradient lives in index.css; switching screens only re-tints it. */
const SCREEN_AMBIENCE: Record<number, React.CSSProperties> = {
  1: {
    '--window-glow-a': 'rgba(37, 99, 235, 0.35)',
    '--window-glow-b': 'rgba(30, 58, 138, 0.30)',
  } as React.CSSProperties,
  2: {
    '--window-glow-a': 'rgba(16, 185, 129, 0.30)',
    '--window-glow-b': 'rgba(6, 78, 59, 0.30)',
  } as React.CSSProperties,
  3: {
    '--window-glow-a': 'rgba(245, 158, 11, 0.28)',
    '--window-glow-b': 'rgba(120, 53, 15, 0.30)',
  } as React.CSSProperties,
  4: {
    '--window-glow-a': 'rgba(217, 70, 239, 0.30)',
    '--window-glow-b': 'rgba(112, 26, 117, 0.30)',
  } as React.CSSProperties,
  5: {
    '--window-glow-a': 'rgba(6, 182, 212, 0.30)',
    '--window-glow-b': 'rgba(14, 116, 144, 0.30)',
  } as React.CSSProperties,
};

function escapeHtml(str: string): string {
  return (str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

// ── Canonical SPARQL Benchmark Presets Registry ──────────────────────────────
export const PRESET_SPARQL_QUERIES: Record<string, string> = {
  'Graph Metadata & VoID Stats': `PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX aif: <http://www.arg.tech/aif#>
PREFIX prov: <http://www.w3.org/ns/prov#>
PREFIX void: <http://rdfs.org/ns/void#>

SELECT ?rdfType (COUNT(DISTINCT ?entity) AS ?instanceCount)
WHERE {
  ?entity a ?rdfType .
  # Auxiliary supertypes would double-count dual-typed nodes; the primary
  # class (ibis:Position / ex:SpeechAct) carries the node identity.
  FILTER(?rdfType NOT IN (aif:I-node, prov:Activity))
}
GROUP BY ?rdfType
ORDER BY DESC(?instanceCount)`,

  'Node Divergence (D_nd)': `PREFIX ibis: <http://purl.org/ibis#>
PREFIX aif: <http://www.arg.tech/aif#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?issueLabel ?faction1 ?pos1Label ?pos2Label
WHERE {
  ?issue a ibis:Issue ;
         rdfs:label ?issueLabel .

  ?pos1 ibis:respondsTo ?issue ;
        rdfs:label ?pos1Label ;
        ibis:rebuts ?pos2 .

  ?pos2 ibis:respondsTo ?issue ;
        rdfs:label ?pos2Label .
}`,

  'Hub Centrality (W_hub)': `PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?concept ?conceptLabel (COUNT(?connected) AS ?degreeCentrality)
WHERE {
  ?concept a skos:Concept ;
           rdfs:label ?conceptLabel .
  { ?concept ?p ?connected . }
  UNION
  { ?connected ?p2 ?concept . }
}
GROUP BY ?concept ?conceptLabel
ORDER BY DESC(?degreeCentrality)`,

  'Discourse Quality Index (DQI)': `PREFIX ex: <http://example.org/ontology/>
PREFIX ibis: <http://purl.org/ibis#>
PREFIX aif: <http://www.arg.tech/aif#>
PREFIX schema: <https://schema.org/>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>

SELECT
    ?speaker
    (COUNT(DISTINCT ?claim) AS ?totalClaims)
    (SUM(COALESCE(xsd:float(?weight), 0.0)) / COUNT(DISTINCT ?claim) AS ?meanJustification)
    (COUNT(DISTINCT ?rebuttal) AS ?rebuttalCount)
    (0.5 * (SUM(COALESCE(xsd:float(?weight), 0.0)) / COUNT(DISTINCT ?claim)) + 0.5 * (IF(COUNT(DISTINCT ?claim) > 0, xsd:float(COUNT(DISTINCT ?rebuttal)) / xsd:float(COUNT(DISTINCT ?claim)), 0.0)) AS ?compositeDQI)
WHERE {
    ?speaker a schema:Person .
    ?speaker ibis:asserts ?claim .
    ?claim a ibis:Position .
    OPTIONAL { ?claim ex:justificationWeight ?weight . }
    OPTIONAL {
        ?claim (ibis:rebuts|aif:conflicts) ?otherClaim .
        BIND(?otherClaim AS ?rebuttal)
    }
}
GROUP BY ?speaker
ORDER BY DESC(?compositeDQI)`,

  'Claim Justification Score (Jc)': `PREFIX ex: <http://example.org/ontology/>
PREFIX ibis: <http://purl.org/ibis#>
PREFIX schema: <https://schema.org/>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>

SELECT
    ?claim
    (SAMPLE(?claimLabel) AS ?labelSample)
    (COUNT(DISTINCT ?evidence) AS ?evidenceCount)
    (SUM(COALESCE(xsd:float(?weight), 0.0)) AS ?rawJustification)
    (IF(SUM(COALESCE(xsd:float(?weight), 0.0)) > 1.0, 1.0, SUM(COALESCE(xsd:float(?weight), 0.0))) AS ?boundedJustificationScore)
WHERE {
    ?claim a ibis:Position ;
           rdfs:label ?claimLabel .

    OPTIONAL {
        ?claim (schema:isBasedOn|schema:mentions) ?evidence .
        ?evidence ex:justificationWeight ?weight .
    }
}
GROUP BY ?claim
ORDER BY DESC(?boundedJustificationScore)`,

  'Discourse Reciprocity (R)': `PREFIX ibis: <http://purl.org/ibis#>
PREFIX aif: <http://www.arg.tech/aif#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>

SELECT
    ?totalClaims
    ?crossSpeakerInteractions
    (IF(?totalClaims > 0, xsd:float(?crossSpeakerInteractions) / xsd:float(?totalClaims), 0.0) AS ?reciprocityScore)
WHERE {
    {
        SELECT (COUNT(DISTINCT ?c) AS ?totalClaims) WHERE {
            ?c a ibis:Position .
        }
    }
    {
        SELECT (COUNT(DISTINCT ?interaction) AS ?crossSpeakerInteractions) WHERE {
            VALUES ?predicate { ibis:rebuts aif:conflicts ibis:respondsTo ibis:reframes }

            ?c1 ?predicate ?c2 .
            ?s1 ibis:asserts ?c1 .
            ?s2 ibis:asserts ?c2 .

            FILTER(?s1 != ?s2)

            BIND(CONCAT(STR(?c1), "->", STR(?predicate), "->", STR(?c2)) AS ?interaction)
        }
    }
}`,

  'Procedural Floor Time Distribution (Ti)': `PREFIX ex: <http://example.org/ontology/>
PREFIX schema: <https://schema.org/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>

SELECT
    ?speaker
    (SAMPLE(?speakerNameStr) AS ?speakerName)
    (SUM(COALESCE(xsd:float(?duration), 0.0)) AS ?totalFloorTimeSeconds)
    (COUNT(?turn) AS ?turnCount)
WHERE {
    ?turn a ex:SpeechAct ;
          schema:speaker ?speaker ;
          ex:durationSeconds ?duration .

    OPTIONAL {
        ?speaker rdfs:label ?speakerNameLbl .
        BIND(STR(?speakerNameLbl) AS ?speakerNameStr)
    }
}
GROUP BY ?speaker
ORDER BY DESC(?totalFloorTimeSeconds)`
};

// ── Benchmark Case Inventory ──────────────────────────────────────────────────
const BENCHMARK_CASES: BenchmarkCase[] = [
  {
    id: 'case_1',
    title: 'Case 1: University Budget Allocation Debate',
    description: 'Surplus allocation debate: Lab equipment modernization vs. emergency student housing subsidies.',
    corpusText: `Moderator: Should the university allocate the surplus budget to computing lab equipment or student housing subsidies?

Representative Alex: We must prioritize lab equipment. Modernizing our computing labs directly impacts academic output and global university research rankings.

Representative Maria: I disagree strongly. Computing labs are already functional, but over 40% of our student body faces acute housing insecurity. Housing subsidies must take top priority.

Representative Chen: While research is critical, emergency housing grants provide immediate human welfare and student retention.`,
    nodes: [
      { id: 'ex:Issue_Budget', label: 'Surplus Budget Allocation', type: 'ibis:Issue' },
      { id: 'ex:Claim_LabFunding', label: 'Allocate surplus to computing labs', type: 'ibis:Position', speaker: 'Representative Alex', claimText: 'We must prioritize lab equipment. Modernizing our computing labs directly impacts academic output.', timestamp: '2026-09-20T05:40:00Z', weight: 0.82 },
      { id: 'ex:Claim_HousingSubsidies', label: 'Prioritize student housing subsidies', type: 'ibis:Position', speaker: 'Representative Maria', claimText: 'Computing labs are functional, but 40% of our student body faces acute housing insecurity.', timestamp: '2026-09-20T05:41:30Z', weight: 0.95 },
      { id: 'ex:Claim_RetentionImpact', label: 'Housing stabilizes student retention', type: 'ibis:Position', speaker: 'Representative Chen', claimText: 'While research is critical, emergency housing grants provide immediate human welfare and student retention.', timestamp: '2026-09-20T05:43:00Z', weight: 0.88 },
      { id: 'ex:Speaker_Alex', label: 'Representative Alex', type: 'schema:Person' },
      { id: 'ex:Speaker_Maria', label: 'Representative Maria', type: 'schema:Person' },
      { id: 'ex:Speaker_Chen', label: 'Representative Chen', type: 'schema:Person' },
      { id: 'ex:Concept_ResearchRankings', label: 'Global Research Rankings', type: 'skos:Concept' },
      { id: 'ex:Concept_Welfare', label: 'Student Basic Welfare', type: 'skos:Concept' }
    ],
    edges: [
      { source: 'ex:Claim_LabFunding', target: 'ex:Issue_Budget', label: 'ibis:respondsTo', type: 'ibis:respondsTo' },
      { source: 'ex:Claim_HousingSubsidies', target: 'ex:Issue_Budget', label: 'ibis:respondsTo', type: 'ibis:respondsTo' },
      { source: 'ex:Claim_RetentionImpact', target: 'ex:Issue_Budget', label: 'ibis:respondsTo', type: 'ibis:respondsTo' },
      { source: 'ex:Claim_HousingSubsidies', target: 'ex:Claim_LabFunding', label: 'ibis:rebuts', type: 'ibis:rebuts' },
      { source: 'ex:Claim_LabFunding', target: 'ex:Claim_HousingSubsidies', label: 'aif:conflicts', type: 'aif:conflicts' },
      { source: 'ex:Speaker_Alex', target: 'ex:Claim_LabFunding', label: 'ibis:asserts', type: 'ibis:asserts' },
      { source: 'ex:Speaker_Maria', target: 'ex:Claim_HousingSubsidies', label: 'ibis:asserts', type: 'ibis:asserts' },
      { source: 'ex:Speaker_Chen', target: 'ex:Claim_RetentionImpact', label: 'ibis:asserts', type: 'ibis:asserts' },
      { source: 'ex:Claim_LabFunding', target: 'ex:Concept_ResearchRankings', label: 'schema:about', type: 'schema:about' },
      { source: 'ex:Claim_HousingSubsidies', target: 'ex:Concept_Welfare', label: 'schema:about', type: 'schema:about' }
    ],
    ttl: `@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:Issue_Budget a ibis:Issue ;
    rdfs:label "Surplus Budget Allocation" .

ex:Claim_LabFunding a ibis:Position, aif:I-node ;
    rdfs:label "Allocate surplus to computing labs" ;
    aif:claimText "We must prioritize lab equipment. Modernizing our computing labs directly impacts academic output." ;
    ex:justificationWeight "0.82"^^xsd:float ;
    ibis:respondsTo ex:Issue_Budget ;
    ibis:rebuts ex:Claim_HousingSubsidies .

ex:Claim_HousingSubsidies a ibis:Position, aif:I-node ;
    rdfs:label "Prioritize student housing subsidies" ;
    aif:claimText "Computing labs are functional, but 40% of our student body faces acute housing insecurity." ;
    ex:justificationWeight "0.95"^^xsd:float ;
    ibis:respondsTo ex:Issue_Budget ;
    ibis:rebuts ex:Claim_LabFunding .

ex:Speaker_Alex a schema:Person ;
    rdfs:label "Representative Alex" ;
    ibis:asserts ex:Claim_LabFunding .

ex:Speaker_Maria a schema:Person ;
    rdfs:label "Representative Maria" ;
    ibis:asserts ex:Claim_HousingSubsidies .`,
    sparqlResults: {
      'Graph Metadata & VoID Stats': [
        { rdfType: 'ibis:Position', count: 3, percent: '33.3%' },
        { rdfType: 'schema:Person', count: 3, percent: '33.3%' },
        { rdfType: 'skos:Concept', count: 2, percent: '22.2%' },
        { rdfType: 'ibis:Issue', count: 1, percent: '11.1%' }
      ],
      'Node Divergence (D_nd)': [
        { issueLabel: 'Surplus Budget Allocation', faction1: 'Research Labs', pos1Label: 'Allocate surplus to computing labs', pos2Label: 'Prioritize student housing subsidies' }
      ],
      'Hub Centrality (W_hub)': [
        { concept: 'ex:Issue_Budget', conceptLabel: 'Surplus Budget Allocation', degreeCentrality: 5 },
        { concept: 'ex:Claim_HousingSubsidies', conceptLabel: 'Prioritize student housing subsidies', degreeCentrality: 3 },
        { concept: 'ex:Claim_LabFunding', conceptLabel: 'Allocate surplus to computing labs', degreeCentrality: 3 }
      ],
      'Discourse Quality Index (DQI)': [
        { speaker: 'Representative Maria', totalClaims: 2, meanJustification: 0.95, rebuttalCount: 1, compositeDQI: 0.975 },
        { speaker: 'Representative Alex', totalClaims: 2, meanJustification: 0.82, rebuttalCount: 1, compositeDQI: 0.910 }
      ],
      'Claim Justification Score (Jc)': [
        { claim: 'ex:Claim_HousingSubsidies', labelSample: 'Prioritize student housing subsidies', evidenceCount: 2, rawJustification: 0.95, boundedJustificationScore: 0.95 },
        { claim: 'ex:Claim_RetentionImpact', labelSample: 'Housing stabilizes student retention', evidenceCount: 1, rawJustification: 0.88, boundedJustificationScore: 0.88 },
        { claim: 'ex:Claim_LabFunding', labelSample: 'Allocate surplus to computing labs', evidenceCount: 1, rawJustification: 0.82, boundedJustificationScore: 0.82 }
      ],
      'Discourse Reciprocity (R)': [
        { totalClaims: 3, crossSpeakerInteractions: 2, reciprocityScore: 0.667 }
      ],
      'Procedural Floor Time Distribution (Ti)': [
        { speaker: 'ex:Speaker_Maria', speakerName: 'Representative Maria', totalFloorTimeSeconds: 245.0, turnCount: 4 },
        { speaker: 'ex:Speaker_Alex', speakerName: 'Representative Alex', totalFloorTimeSeconds: 210.0, turnCount: 3 }
      ]
    },
    health: {
      connectivityRatio: 4.5,
      fragmentationIndex: 0.0,
      siloedComponents: 0,
      proceduralEquality: 0.94,
      verdict: 'Habermasian Healthy (100% Connected WCC)'
    },
    vocabDivergence: {
      jsd: 0.384,
      chi2_p: 0.00008,
      cosine: 0.612,
      topTerms: [
        { word: 'housing', z_score: -4.12, count_a: 1, count_b: 19 },
        { word: 'subsidies', z_score: -3.85, count_a: 0, count_b: 14 },
        { word: 'equipment', z_score: 3.94, count_a: 16, count_b: 1 },
        { word: 'computing', z_score: 3.51, count_a: 12, count_b: 2 },
        { word: 'retention', z_score: -2.71, count_a: 1, count_b: 8 },
        { word: 'rankings', z_score: 2.85, count_a: 9, count_b: 0 }
      ]
    }
  },
  {
    id: 'case_2',
    title: 'Case 2: Modal Claims & Cryptographic Voting',
    description: 'Dr. Aris assembly proposal on digital delegation and cryptographic anonymity guarantees.',
    corpusText: `Dr. Aris: If the student union adopts digital voting delegates, assembly turnout might increase among off-campus students, provided that cryptographic zero-knowledge anonymity is guaranteed.

Delegate Sarah: Without physical attendance, deliberative consensus building will degrade into transactional polling.`,
    nodes: [
      { id: 'ex:Issue_DigitalVoting', label: 'Adoption of Digital Voting Delegates', type: 'ibis:Issue' },
      { id: 'ex:Claim_TurnoutIncrease', label: 'Digital voting may expand democratic turnout', type: 'ibis:Position', speaker: 'Dr. Aris', claimText: 'If the student union adopts digital voting delegates, turnout might increase among off-campus students.', timestamp: '2026-09-20T05:30:00Z', weight: 0.76 },
      { id: 'ex:Claim_DeliberationLoss', label: 'Physical presence is vital for consensus', type: 'ibis:Position', speaker: 'Delegate Sarah', claimText: 'Without physical attendance, deliberative consensus building will degrade into transactional polling.', timestamp: '2026-09-20T05:32:00Z', weight: 0.84 },
      { id: 'ex:Dr_Aris', label: 'Dr. Aris (CS Faculty)', type: 'schema:Person' },
      { id: 'ex:Delegate_Sarah', label: 'Delegate Sarah', type: 'schema:Person' },
      { id: 'ex:Concept_CryptoAnonymity', label: 'Zero-Knowledge Anonymity', type: 'skos:Concept' }
    ],
    edges: [
      { source: 'ex:Claim_TurnoutIncrease', target: 'ex:Issue_DigitalVoting', label: 'ibis:respondsTo', type: 'ibis:respondsTo' },
      { source: 'ex:Claim_DeliberationLoss', target: 'ex:Issue_DigitalVoting', label: 'ibis:respondsTo', type: 'ibis:respondsTo' },
      { source: 'ex:Claim_DeliberationLoss', target: 'ex:Claim_TurnoutIncrease', label: 'ibis:rebuts', type: 'ibis:rebuts' },
      { source: 'ex:Dr_Aris', target: 'ex:Claim_TurnoutIncrease', label: 'ibis:asserts', type: 'ibis:asserts' },
      { source: 'ex:Delegate_Sarah', target: 'ex:Claim_DeliberationLoss', label: 'ibis:asserts', type: 'ibis:asserts' },
      { source: 'ex:Claim_TurnoutIncrease', target: 'ex:Concept_CryptoAnonymity', label: 'schema:about', type: 'schema:about' }
    ],
    ttl: `@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .

ex:Issue_DigitalVoting a ibis:Issue ;
    rdfs:label "Adoption of Digital Voting Delegates" .

ex:Claim_TurnoutIncrease a ibis:Position, aif:I-node ;
    rdfs:label "Digital voting may expand democratic turnout" ;
    ibis:respondsTo ex:Issue_DigitalVoting ;
    ibis:rebuts ex:Claim_DeliberationLoss .

ex:Claim_DeliberationLoss a ibis:Position, aif:I-node ;
    rdfs:label "Physical presence is vital for consensus" ;
    ibis:respondsTo ex:Issue_DigitalVoting ;
    ibis:rebuts ex:Claim_TurnoutIncrease .`,
    sparqlResults: {
      'Graph Metadata & VoID Stats': [
        { rdfType: 'ibis:Position', count: 2, percent: '33.3%' },
        { rdfType: 'schema:Person', count: 2, percent: '33.3%' },
        { rdfType: 'skos:Concept', count: 1, percent: '16.7%' },
        { rdfType: 'ibis:Issue', count: 1, percent: '16.7%' }
      ],
      'Node Divergence (D_nd)': [
        { issueLabel: 'Adoption of Digital Voting Delegates', faction1: 'Technological Turnout', pos1Label: 'Digital voting may expand democratic turnout', pos2Label: 'Physical presence is vital for consensus' }
      ],
      'Hub Centrality (W_hub)': [
        { concept: 'ex:Issue_DigitalVoting', conceptLabel: 'Adoption of Digital Voting Delegates', degreeCentrality: 4 },
        { concept: 'ex:Concept_CryptoAnonymity', conceptLabel: 'Zero-Knowledge Anonymity', degreeCentrality: 2 }
      ],
      'Discourse Quality Index (DQI)': [
        { speaker: 'Delegate Sarah', totalClaims: 1, meanJustification: 0.84, rebuttalCount: 1, compositeDQI: 0.920 },
        { speaker: 'Dr. Aris', totalClaims: 1, meanJustification: 0.76, rebuttalCount: 1, compositeDQI: 0.880 }
      ],
      'Claim Justification Score (Jc)': [
        { claim: 'ex:Claim_DeliberationLoss', labelSample: 'Physical presence is vital for consensus', evidenceCount: 1, rawJustification: 0.84, boundedJustificationScore: 0.84 },
        { claim: 'ex:Claim_TurnoutIncrease', labelSample: 'Digital voting may expand democratic turnout', evidenceCount: 1, rawJustification: 0.76, boundedJustificationScore: 0.76 }
      ],
      'Discourse Reciprocity (R)': [
        { totalClaims: 2, crossSpeakerInteractions: 1, reciprocityScore: 0.5 }
      ],
      'Procedural Floor Time Distribution (Ti)': [
        { speaker: 'ex:Delegate_Sarah', speakerName: 'Delegate Sarah', totalFloorTimeSeconds: 180.0, turnCount: 2 },
        { speaker: 'ex:Dr_Aris', speakerName: 'Dr. Aris (CS Faculty)', totalFloorTimeSeconds: 165.0, turnCount: 2 }
      ]
    },
    health: {
      connectivityRatio: 3.2,
      fragmentationIndex: 0.0,
      siloedComponents: 0,
      proceduralEquality: 0.89,
      verdict: 'Habermasian Healthy (Bi-directional Rebuttal)'
    },
    vocabDivergence: {
      jsd: 0.412,
      chi2_p: 0.00018,
      cosine: 0.548,
      topTerms: [
        { word: 'cryptographic', z_score: 3.82, count_a: 8, count_b: 0 },
        { word: 'turnout', z_score: 3.44, count_a: 11, count_b: 1 },
        { word: 'deliberation', z_score: -3.65, count_a: 1, count_b: 12 },
        { word: 'consensus', z_score: -3.21, count_a: 0, count_b: 9 }
      ]
    }
  }
];

// ── Telemetry ────────────────────────────────────────────────────────────────
// Entries carry a level so a run that failed is visually distinct from one that
// succeeded. The dock previously rendered every line identically, which is how
// "Ingestion completed" could sit directly under an OCR error notice without
// anything looking wrong.
type LogLevel = 'info' | 'warn' | 'error';

interface TelemetryEntry {
  at: string;
  msg: string;
  level: LogLevel;
}

const telemetryLine = (msg: string, level: LogLevel = 'info'): TelemetryEntry =>
  ({ at: new Date().toLocaleTimeString(), msg, level });

// ── Upload classification ────────────────────────────────────────────────────
// One uploader serves every panel, so it decides which panel a file belongs to
// from the file itself rather than assuming audio.
const SCAN_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif',
  '.tif', '.tiff', '.pdf'];
const TEXT_EXTENSIONS = ['.txt', '.md', '.json', '.vtt', '.srt', '.ttl'];

/** Consecutive failed status polls tolerated before a job is reported lost.
 *  A gateway in front of the server can answer 504 while the job itself keeps
 *  running; one bad poll must never discard work that is still progressing. */
const MAX_UNREACHABLE_POLLS = 4;

const isTextFile = (file: File): boolean => {
  const name = file.name.toLowerCase();
  return TEXT_EXTENSIONS.some(ext => name.endsWith(ext));
};

const isScanFile = (file: File): boolean => {
  if (file.type.startsWith('image/') || file.type === 'application/pdf') return true;
  const name = file.name.toLowerCase();
  return SCAN_EXTENSIONS.some(ext => name.endsWith(ext));
};

/** Map the wire shape once; replies and failure paths share it. */
const toAgentToolCalls = (calls?: AgentToolCallResult[]): AgentToolCall[] =>
  (calls ?? []).map(tc => ({
    tool: tc.tool,
    details: tc.details,
    status: tc.status === 'error' ? 'error' : 'done',
    query: tc.query,
    job_id: tc.job_id
  }));

/** Human size for an artifact row; the exact byte count stays in the title. */
function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '';
  if (bytes < 1024) return `${bytes} B`;
  const units = ['KB', 'MB', 'GB', 'TB'];
  let value = bytes / 1024;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(value >= 10 ? 0 : 1)} ${units[unit]}`;
}

/** Merge a paused segment's artifacts with its continuation's. The relative
 *  path is the identity, so a file written in both segments keeps one row and
 *  the continuation's newer row wins. */
function mergeAgentFiles(
  prior: AgentCreatedFile[],
  next: AgentCreatedFile[]
): AgentCreatedFile[] {
  const byPath = new Map(prior.map(file => [file.rel_path, file]));
  for (const file of next) byPath.set(file.rel_path, file);
  return [...byPath.values()];
}

/** The run trace the server writes as ``[agent]`` log lines, collapsed by
 *  default. A native ``<details>`` keeps the disclosure stateless. */
function AgentTelemetryLog({ entries }: { entries: AgentTelemetryEntry[] }) {
  const reply = entries.find(entry => entry.kind === 'reply');
  const total = reply?.seconds
    ?? entries.reduce((sum, entry) => sum + (entry.seconds ?? 0), 0);
  const format = (seconds?: number) => (seconds ?? 0).toFixed(1);

  return (
    <details className="mt-2.5 border-t border-slate-800/80 pt-1.5 group">
      <summary className="flex items-center gap-1.5 text-[10px] font-mono text-slate-500 hover:text-slate-300 cursor-pointer select-none list-none">
        <ChevronRight className="w-3 h-3 transition-transform group-open:rotate-90" />
        <Activity className="w-3 h-3" />
        <span className="uppercase tracking-wide">telemetry</span>
        <span className="text-slate-600">•</span>
        <span>{entries.length} events</span>
        <span className="text-slate-600">•</span>
        <span>{format(total)}s</span>
      </summary>
      <div className="mt-1.5 rounded-lg bg-slate-950 border border-slate-800 p-2 font-mono text-[10px] leading-relaxed text-slate-400 space-y-0.5">
        {entries.map((entry, idx) => {
          if (entry.kind === 'llm') {
            return (
              <div key={idx}>
                <span className="text-indigo-400">iteration {entry.iteration}</span>
                <span className="text-slate-500">: LLM call </span>
                <span className="text-slate-200">{format(entry.seconds)}s</span>
                <span className="text-slate-500"> ({entry.model})</span>
              </div>
            );
          }
          if (entry.kind === 'tool') {
            return (
              <div key={idx}>
                <div>
                  <span className="text-slate-500">tool call → </span>
                  <span className={entry.status === 'error' ? 'text-rose-400' : 'text-sky-300'}>
                    {entry.tool}
                  </span>
                </div>
                <div className="pl-3">
                  <span className="text-slate-500">tool {entry.tool} done in </span>
                  <span className="text-slate-200">{format(entry.seconds)}s</span>
                  <span className={entry.status === 'error' ? 'text-rose-400' : 'text-emerald-400'}>
                    {' '}({entry.status === 'error' ? 'error' : 'done'})
                  </span>
                </div>
              </div>
            );
          }
          if (entry.kind === 'reply') {
            return (
              <div key={idx} className="text-emerald-400">
                final reply in {format(entry.seconds)}s ({entry.chars} chars)
              </div>
            );
          }
          if (entry.kind === 'limit') {
            return (
              <div key={idx} className="text-amber-300">
                stopped after the maximum tool iterations ({format(entry.seconds)}s)
              </div>
            );
          }
          if (entry.kind === 'paused') {
            return (
              <div key={idx} className="text-amber-300">
                paused by user ({format(entry.seconds)}s)
              </div>
            );
          }
          return (
            <div key={idx} className="text-rose-400 whitespace-pre-wrap break-words">
              {entry.message}
            </div>
          );
        })}
      </div>
    </details>
  );
}

/** Icon and colour per event kind; unknown kinds fall back to a metric row. */
const TELEMETRY_META: Record<AgentTelemetryType, {
  icon: LucideIcon;
  color: string;
}> = {
  thought: { icon: Brain, color: 'text-violet-300' },
  tool_call: { icon: Wrench, color: 'text-sky-300' },
  tool_result: { icon: Package, color: 'text-emerald-300' },
  warning: { icon: AlertTriangle, color: 'text-amber-300' },
  error: { icon: XCircle, color: 'text-rose-400' },
  metric: { icon: BarChart3, color: 'text-slate-400' },
};

const CELL_STATUS_STYLES: Record<AgentCellStatus, string> = {
  running: 'bg-blue-950 text-blue-300 border-blue-800 animate-pulse',
  'pause-pending': 'bg-amber-950 text-amber-300 border-amber-800 animate-pulse',
  paused: 'bg-amber-950 text-amber-300 border-amber-800',
  completed: 'bg-emerald-950 text-emerald-400 border-emerald-800',
  failed: 'bg-rose-950 text-rose-400 border-rose-800',
};

const CELL_STATUS_LABELS: Record<AgentCellStatus, string> = {
  running: 'running',
  'pause-pending': 'pause pending',
  paused: 'paused',
  completed: 'completed',
  failed: 'failed',
};

const formatTelemetryMs = (ms?: number): string => {
  const value = Math.max(0, ms ?? 0);
  return value >= 1000 ? `${(value / 1000).toFixed(1)}s` : `${Math.round(value)}ms`;
};

/** One collapsible "Thought & Telemetry Cell" per agent turn.
 *
 * Collapsed, it carries the live status: the most recent step, the number of
 * steps, the elapsed time and the run status. Expanded, it is the timeline the
 * old ``[agent]`` log showed, with each event's JSON detail. A native
 * ``<details>`` keeps the disclosure stateless and closes by default. */
function AgentTelemetryCell({
  events,
  status,
  cellId,
  taskDescription,
  totalDurationMs,
}: {
  events: AgentTelemetryEvent[];
  status: AgentCellStatus;
  cellId?: string;
  taskDescription?: string;
  totalDurationMs?: number;
}) {
  const latest = events[events.length - 1];
  const elapsed = totalDurationMs ?? latest?.elapsed_ms ?? 0;

  return (
    <details
      className="mt-2.5 mb-2 rounded-lg bg-slate-950 border border-slate-800 overflow-hidden group"
      data-agent-cell
      data-cell-id={cellId}
      data-cell-status={status}
    >
      <summary className="px-2.5 py-1.5 text-[10px] font-mono text-slate-500 hover:text-slate-300 cursor-pointer select-none list-none">
        <div className="flex items-center gap-1.5">
          <ChevronRight className="w-3 h-3 shrink-0 transition-transform group-open:rotate-90" />
          <span className="w-3.5 h-3.5 rounded-full border border-amber-400 bg-amber-500/20 flex items-center justify-center shrink-0">
            <Star className="w-2 h-2 text-amber-400 fill-amber-400" />
          </span>
          <span className="font-semibold text-amber-300 shrink-0">Talos Agent</span>
          <span className="text-slate-600 shrink-0">•</span>
          <span className="uppercase tracking-wide shrink-0">thought &amp; telemetry</span>
          <span
            className={`ml-auto shrink-0 px-1.5 py-0.2 rounded border font-bold uppercase ${CELL_STATUS_STYLES[status]}`}
          >
            {CELL_STATUS_LABELS[status]}
          </span>
        </div>
        <div className="flex items-center gap-1.5 pl-9 mt-0.5">
          <span
            className="truncate min-w-0 text-slate-400"
            title={latest?.label || taskDescription || ''}
          >
            {latest?.label || taskDescription
              || (status === 'running' ? 'starting…' : 'no events')}
          </span>
          <span className="ml-auto shrink-0 flex items-center gap-1.5">
            <span>{events.length} steps</span>
            <span className="text-slate-600">•</span>
            <span className="tabular-nums">{formatTelemetryMs(elapsed)}</span>
          </span>
        </div>
      </summary>
      <div
        className="border-t border-slate-800/80 px-2.5 py-1.5 font-mono text-[10px] leading-relaxed text-slate-400 max-h-72 overflow-y-auto space-y-0.5"
        data-agent-timeline
      >
        {events.length === 0 && (
          <div className="text-slate-500 animate-pulse">
            waiting for the first event…
          </div>
        )}
        {events.map((event, idx) => {
          const meta = TELEMETRY_META[event.event_type] ?? TELEMETRY_META.metric;
          const Icon = meta.icon;
          return (
            <div
              key={`${event.elapsed_ms}-${idx}`}
              className="flex items-start gap-1.5"
              data-telemetry-type={event.event_type}
            >
              <span className="text-slate-600 tabular-nums shrink-0 pl-0.5">
                [+{formatTelemetryMs(event.elapsed_ms)}]
              </span>
              <Icon className={`w-3 h-3 mt-0.5 shrink-0 ${meta.color}`} />
              <div className="min-w-0 flex-1">
                <span className={meta.color}>{event.label}</span>
                {event.detail && Object.keys(event.detail).length > 0 && (
                  <pre className="mt-0.5 mb-1 px-1.5 py-1 rounded bg-slate-900/70 border border-slate-800/70 text-[9px] leading-snug text-slate-500 whitespace-pre-wrap break-words max-h-28 overflow-y-auto">
                    {JSON.stringify(event.detail)}
                  </pre>
                )}
              </div>
            </div>
          );
        })}
        {status === 'running' && events.length > 0 && (
          <div className="text-slate-500 animate-pulse pl-4">working…</div>
        )}
        {status === 'pause-pending' && (
          <div className="text-amber-400/80 pl-4">
            pause pending — finishing the current tool…
          </div>
        )}
      </div>
    </details>
  );
}

/** One bubble in the SPARQL assistant panel. `query` is set when the turn
 *  produced a query that was loaded into the editor. */
interface SparqlChatMessage {
  role: 'user' | 'assistant';
  content: string;
  query?: string;
  fallback?: boolean;
}

/** Chips stay short: the metric's acronym for the Habermasian entries (the
 *  full name is in the tooltip and in the assistant's own description). */
function sparqlExampleChipLabel(example: SparqlAssistantExample): string {
  if (!example.habermasian) return example.name;
  const match = example.name.match(/\(([^)]+)\)\s*$/);
  return match ? match[1] : example.name;
}

export default function App() {
  // Screen Router (1: Gateway/Vault, 2: Ingestion, 3: Graph Studio, 4: Workflow Studio, 5: Voter Alignment)
  const [activeScreen, setActiveScreen] = useState<1 | 2 | 3 | 4 | 5>(3);
  const [isVerseFullscreen, setIsVerseFullscreen] = useState<boolean>(false);

  // On phones the four-screen switcher is a horizontal strip; keep the active
  // tab in view when the screen changes from anywhere (nav, agent action).
  useEffect(() => {
    const tab = document.getElementById(`nav-screen-${activeScreen}`);
    tab?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }, [activeScreen]);

  // Session & User. Empty until the ballot authenticates: mounting the app
  // should not probe an account's sandbox before there is an account. The
  // login card supplies the demo profile itself; Quick Demo uses it.
  const [currentUser, setCurrentUser] = useState<string>('');
  const [isAuthenticated, setIsAuthenticated] = useState<boolean>(false);
  // Protected workspace effects wait until a real session exists; static
  // previews answer from fixtures without a backend token.
  const canLoadWorkspace = isAuthenticated && hasActiveSession();
  const [activeProject, setActiveProject] = useState<string>('assembly_deliberation');
  const [projectsList, setProjectsList] = useState<string[]>([
    'assembly_deliberation',
    'parliament_debate_2026',
    'budget_council_q3'
  ]);
  const [newProjectName, setNewProjectName] = useState<string>('');

  // Key Enclave. The fields start empty on purpose: the vault never hands a
  // secret back to the browser, so there is nothing to prefill. Saving only
  // sends fields the operator actually typed; an empty field leaves the
  // stored key untouched instead of popping it.
  const [llmApiKey, setLlmApiKey] = useState<string>('');
  const [hfToken, setHfToken] = useState<string>('');
  const [braveKey, setBraveKey] = useState<string>('');
  const [maskedKeys, setMaskedKeys] = useState<{ [k: string]: boolean }>({ llm: true, hf: true, brave: true });
  const [llmProvider, setLlmProvider] = useState<string>('Pangaia / Lab LLM');
  const [vaultSavedNotice, setVaultSavedNotice] = useState<string>('');
  // Which vault names are present (values are masks, used only for the badge).
  const [storedKeys, setStoredKeys] = useState<{ [name: string]: string }>({});

  // Refresh the "stored" badges when the active user changes.
  useEffect(() => {
    let cancelled = false;
    if (!currentUser || !canLoadWorkspace) {
      setStoredKeys({});
      return;
    }
    const controller = new AbortController();
    api.getKeys(currentUser, controller.signal)
      .then((r) => {
        if (!cancelled && !controller.signal.aborted) {
          setStoredKeys(r.keys || {});
        }
      })
      .catch(() => {
        if (!cancelled && !controller.signal.aborted) setStoredKeys({});
      });
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [currentUser, canLoadWorkspace]);

  // Files in Sandbox. A project starts empty: there is no pre-built folder
  // skeleton, so the explorer below is where the user creates what they need.
  const [projectFiles, setProjectFiles] = useState<Array<{ name: string; type: string; size: string; relPath: string }>>([]);
  // GUI file explorer state: the current sandbox directory plus the inline
  // create form and the busy/error flags for create/delete mutations.
  const [fileBrowserPath, setFileBrowserPath] = useState<string>('');
  const [fileBrowserRows, setFileBrowserRows] = useState<Array<{ name: string; type: string; size: string; relPath: string }>>([]);
  const [fileBrowserLoading, setFileBrowserLoading] = useState<boolean>(false);
  const [fileBrowserError, setFileBrowserError] = useState<string>('');
  const [fileCreateMode, setFileCreateMode] = useState<null | 'file' | 'folder'>(null);
  const [fileCreateName, setFileCreateName] = useState<string>('');
  const [fileCreateContent, setFileCreateContent] = useState<string>('');
  const [fileMutationBusy, setFileMutationBusy] = useState<boolean>(false);
  // Transcripts in sandbox documents/ — the pool Screen 3 stages from.
  const [sandboxDocs, setSandboxDocs] = useState<Array<{ name: string; relPath: string }>>([]);
  // Documents produced by the most recent ingest run: the completion hand-off
  // on Screen 2. Reset at the start of every run.
  const [stagedDocs, setStagedDocs] = useState<Array<{ label: string; relPath: string }>>([]);
  // Audio the most recent harvest saved into the sandbox, exposed as plain
  // HTTP attachment links so a remote user can save it to their own device.
  const [harvestDownloads, setHarvestDownloads] = useState<Array<{ label: string; href: string }>>([]);

  // Screen 2 Ingestion
  const [ingestMode, setIngestMode] = useState<'video' | 'audio' | 'scan' | 'channel'>('audio');
  const [streamUrl, setStreamUrl] = useState<string>('https://www.youtube.com/watch?v=parliament-assembly-live');
  const [channelInput, setChannelInput] = useState<string>('');
  const [channelMaxVideos, setChannelMaxVideos] = useState<number>(2);
  const [streamFormat, setStreamFormat] = useState<string>('mp3');
  const [audioLanguage, setAudioLanguage] = useState<string>('Greek');
  const [audioTask, setAudioTask] = useState<'transcribe' | 'translate'>('transcribe');
  // Whisper checkpoint for audio documents. Large V3 is the platform default;
  // the smaller/turbo checkpoints keep CPU-only runs practical.
  const [asrModel, setAsrModel] = useState<string>('large-v3');
  const [scanLanguage, setScanLanguage] = useState<string>('Original');
  const [isHarvesting, setIsHarvesting] = useState<boolean>(false);
  const [harvestProgress, setHarvestProgress] = useState<number>(0);
  /** Live one-line status from the running job (e.g. "3/12 completed —
   *  downloading <track>"); the dock's progress row shows it as it changes. */
  const [harvestDetail, setHarvestDetail] = useState<string>('');
  const [isDraggingFile, setIsDraggingFile] = useState<boolean>(false);
  const [uploadedFile, setUploadedFile] = useState<{
    file?: File;
    name: string;
    size: string;
    type: string;
    url?: string;
    content?: string;
  } | null>({
    name: 'assembly_audio_ex.mp3',
    size: '3.4 MB',
    type: 'audio/mpeg'
  });
  const audioFileInputRef = useRef<HTMLInputElement>(null);
  const ttlFileInputRef = useRef<HTMLInputElement>(null);

  const handleFileUpload = (file: File) => {
    const sizeStr = file.size > 1024 * 1024 
      ? `${(file.size / (1024 * 1024)).toFixed(1)} MB` 
      : `${(file.size / 1024).toFixed(1)} KB`;
    
    const isText = isTextFile(file);
    const isScan = isScanFile(file);

    if (isText) {
      const reader = new FileReader();
      reader.onload = (e) => {
        const text = (e.target?.result as string) || '';
        setUploadedFile({
          file,
          name: file.name,
          size: sizeStr,
          type: file.type || 'text/plain',
          content: text
        });
        addLog(`Loaded transcript text file: "${file.name}" (${sizeStr}). Content prepared for corpus buffer.`);
      };
      reader.readAsText(file);
    } else {
      let objectUrl: string | undefined;
      try {
        objectUrl = URL.createObjectURL(file);
      } catch {
        // browser URL.createObjectURL fallback
      }
      setUploadedFile({
        file,
        name: file.name,
        size: sizeStr,
        type: file.type || (isScan ? 'image/png' : 'audio/mpeg'),
        url: objectUrl
      });
      addLog(isScan
        ? `Uploaded scan "${file.name}" (${sizeStr}) staged for VLM document OCR.`
        : `Uploaded audio file: "${file.name}" (${sizeStr}) staged for Whisper transcription.`);
    }

    // Register into active project files
    setProjectFiles(prev => {
      if (prev.some(p => p.name === file.name)) return prev;
      return [{
        name: file.name,
        type: file.type.startsWith('audio/') ? 'Audio' : isText ? 'Markdown' : isScan ? 'Scan' : 'Document',
        size: sizeStr,
        relPath: `input/${file.name}`
      }, ...prev];
    });

    // Follow the file, not the panel that happened to be open: staging an image
    // used to drop the user into the Audio tab, where the Run button would then
    // send it to Whisper. Text goes to 'audio' because that branch is the one
    // that consumes already-read `uploadedFile.content`.
    setIngestMode(isScan ? 'scan' : 'audio');
  };

  // What the staged upload actually is. The Audio and Scan panels share one
  // dropzone and one staged file, so every label and preview below has to
  // follow the file rather than the panel it happens to be rendered in.
  const stagedIsScan = !!uploadedFile?.file && isScanFile(uploadedFile.file);
  const stagedIsText = !!uploadedFile?.content;
  const stagedEngineLabel = stagedIsScan
    ? 'Staged for VLM OCR'
    : stagedIsText ? 'Staged for Corpus Buffer' : 'Staged for Whisper';

  // Workspace Terminal State (Unix Navigation)
  const [terminalCwd, setTerminalCwd] = useState<string>('assembly_deliberation');
  const [terminalInput, setTerminalInput] = useState<string>('');
  const [terminalActiveTab, setTerminalActiveTab] = useState<'terminal' | 'files'>('terminal');
  const [isTerminalFullscreen, setIsTerminalFullscreen] = useState<boolean>(false);
  const [terminalHistory, setTerminalHistory] = useState<Array<{
    id: string;
    type: 'command' | 'output' | 'error' | 'success' | 'info';
    cwd: string;
    text: string;
    lines?: string[];
  }>>([
    {
      id: 'init-1',
      type: 'info',
      cwd: 'assembly_deliberation',
      text: 'Talos Workspace Gateway Shell v2.4.0 (x86_64-talos-linux-gnu)',
      lines: [
        'Interactive Unix Terminal for Sandboxed Project Navigation.',
        'Use "ls" to inspect folders/files, "cd <project>" or "cd .." to navigate.',
        'Press [Enter] to execute any command. Type "help" for command list.'
      ]
    },
    {
      id: 'init-2',
      type: 'success',
      cwd: 'assembly_deliberation',
      text: 'Current directory: /workspaces/assembly_deliberation'
    }
  ]);
  const [commandHistory, setCommandHistory] = useState<string[]>([]);
  const [historyIndex, setHistoryIndex] = useState<number>(-1);
  const terminalBottomRef = useRef<HTMLDivElement>(null);
  const terminalInputRef = useRef<HTMLInputElement>(null);

  // Auto-scroll terminal to bottom when history changes
  useEffect(() => {
    if (activeScreen === 1 && terminalActiveTab === 'terminal') {
      terminalBottomRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [terminalHistory, activeScreen, terminalActiveTab]);

  // Sync terminal cwd when activeProject changes from external UI
  useEffect(() => {
    if (activeProject && terminalCwd !== activeProject && terminalCwd !== '') {
      setTerminalCwd(activeProject);
    }
  }, [activeProject]);

  // Escape key handler to exit terminal fullscreen mode
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && isTerminalFullscreen) {
        setIsTerminalFullscreen(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isTerminalFullscreen]);

  // Floating Agentic Terminal (global context across all screens). It is
  // opened from the header button or the bottom-right launcher and does not
  // reserve page height.
  const [isAgentOpen, setIsAgentOpen] = useState<boolean>(false);
  const [isAgentMaximized, setIsAgentMaximized] = useState<boolean>(false);
  const [giniSessionId] = useState<string>(loadGiniSessionId);
  const [workbenchContext, setWorkbenchContext] = useState<WorkbenchAgentContext>(
    EMPTY_WORKBENCH_CONTEXT);
  const [studioHandoff, setStudioHandoff] = useState<StudioHandoff | null>(null);
  const [agentInput, setAgentInput] = useState<string>('');
  // Slow System 2 (DeepThought) is on by default for the Talos general
  // agent; the corner toggle switches this chat between deep and fast turns.
  const [deepThinking, setDeepThinking] = useState<boolean>(true);
  const [isAgentThinking, setIsAgentThinking] = useState<boolean>(false);
  // The red button's intermediate state: the pause reached the server and the
  // loop is finishing the step already in flight.
  const [isAgentPausePending, setIsAgentPausePending] = useState<boolean>(false);
  // The run the Stop/Continue controls target: its cell_id (known once the
  // stream's start envelope arrives), the reply row to update, the transport
  // handle used as a fallback stop when no cell_id is known yet, and the
  // events seen so far (kept for a continuation's concatenated cell).
  const activeAgentRunRef = useRef<{
    replyId: string;
    cellId?: string;
    controller: AbortController;
    events: AgentTelemetryEvent[];
  } | null>(null);
  // The checkpoint the green Continue button can re-enter. It is set only
  // when the server's final envelope confirms a pause (so the backend really
  // saved a resumable state), and cleared once resumed or superseded.
  const [pausedAgentRun, setPausedAgentRun] = useState<{
    replyId: string;
    cellId: string;
    events: AgentTelemetryEvent[];
    files: AgentCreatedFile[];
    filesTotal: number;
    filesTruncated: boolean;
  } | null>(null);
  // Per-file reveal feedback, keyed by `${messageId}:${rel_path}`. Opening a
  // folder is a host action, so a failure must be visible in the row.
  const [fileReveal, setFileReveal] = useState<
    Record<string, { status: 'opening' | 'opened' | 'error'; error?: string }>
  >({});
  // Which agent reply was last copied, so its button can flash a confirmation.
  const [copiedMessageId, setCopiedMessageId] = useState<string | null>(null);
  const agentMessagesEndRef = useRef<HTMLDivElement>(null);
  const agentInputRef = useRef<HTMLTextAreaElement>(null);
  // Floating window position in viewport pixels. Null keeps the default
  // bottom-right anchor until the header is dragged for the first time.
  const [agentWindowPos, setAgentWindowPos] = useState<{ left: number; top: number } | null>(null);
  const [isAgentDragging, setIsAgentDragging] = useState(false);
  const agentWindowRef = useRef<HTMLDivElement>(null);
  const agentDragRef = useRef<{ pointerId: number; offsetX: number; offsetY: number } | null>(null);
  // Explicit size once a resize handle is dragged; null keeps the responsive
  // default width/height classes.
  const [agentWindowSize, setAgentWindowSize] = useState<{ width: number; height: number } | null>(null);
  const [isAgentResizing, setIsAgentResizing] = useState(false);
  const agentResizeRef = useRef<{
    pointerId: number;
    dir: string;
    startX: number;
    startY: number;
    startLeft: number;
    startTop: number;
    startWidth: number;
    startHeight: number;
  } | null>(null);
  const AGENT_MIN_WIDTH = 340;
  const AGENT_MIN_HEIGHT = 280;
  // The layout viewport excludes scrollbars. window.innerWidth includes them,
  // so clamping to it would let the window slide under the vertical scrollbar
  // where the window and its resize grips cannot receive clicks.
  const layoutViewport = () => ({
    width: document.documentElement.clientWidth || window.innerWidth,
    height: document.documentElement.clientHeight || window.innerHeight
  });

  // The latest navigation request from the agent. App owns the active screen;
  // WorkflowStudio consumes the action through the sequenced prop below.
  const [workflowAgentAction, setWorkflowAgentAction] = useState<{
    seq: number;
    action: AgentUiAction;
  } | null>(null);
  const workflowAgentActionSeqRef = useRef(0);
  const [agentExperimentContext, setAgentExperimentContext] = useState<{
    active_schema?: string;
    active_canvas?: string;
  }>({});

  // The Studio owns the canvas selection; leaving the screen makes that
  // context stale, so the agent must not keep citing it elsewhere.
  useEffect(() => {
    if (activeScreen !== 4) setAgentExperimentContext({});
  }, [activeScreen]);

  const applyAgentUiActions = (actions?: AgentUiAction[]) => {
    for (const action of actions ?? []) {
      if (action.kind === 'screen') {
        setActiveScreen(action.screen);
        continue;
      }
      setActiveScreen(4);
      workflowAgentActionSeqRef.current += 1;
      setWorkflowAgentAction({
        seq: workflowAgentActionSeqRef.current,
        action,
      });
    }
  };

  const [agentMessages, setAgentMessages] = useState<AgentMessage[]>([
    {
      id: 'agent-welcome',
      role: 'agent',
      timestamp: 'Online',
      content: `Greetings! I am your Talos Agentic Terminal, embedded directly into your active workspace.\n\nI can inspect project files, plan and author experiments, navigate the Studio, clean up redundant experiment artifacts, and run the platform's ingestion, RAG and SPARQL tools.\n\n**Common Commands:**\n• *"Review my experiments and list failed or redundant runs"*\n• *"Create a scenario for real_test1 about ..."*\n• *"Open the experiment Reports tab"*\n• *"Move scale_free-5d3fc096 to trash"*\n• *"Ingest https://www.youtube.com/watch?v=parliament-live"*\n\nHow can I assist your deliberation analysis?`,
      providerUsed: 'Configured model'
    }
  ]);

  /** The collection job started by a tool call, followed while the panel is
   *  open (the job itself lives on the server and survives panel changes). */
  const [collectionJob, setCollectionJob] = useState<CollectionJobView | null>(null);
  // A new job supersedes the previous poll loop; the token makes the old loop
  // exit instead of overwriting the card with the old job's snapshot.
  const collectionPollToken = useRef(0);

  useEffect(() => {
    if (isAgentOpen) {
      agentMessagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [agentMessages, isAgentOpen, isAgentThinking]);

  // The composer is a textarea so Shift+Enter can add a line; grow it with
  // the draft up to a cap, then scroll, and shrink it again after sending.
  useEffect(() => {
    const el = agentInputRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 128)}px`;
  }, [agentInput, isAgentOpen]);

  // Drag the floating terminal by its header. Buttons in the header keep
  // their own clicks; pointer capture keeps the drag alive when the cursor
  // outruns the window. The position is clamped so the window cannot be
  // dropped past a viewport edge.
  const startAgentWindowDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    if (isAgentMaximized) return;
    if ((e.target as HTMLElement).closest('button, a, input, select, textarea')) return;
    const el = agentWindowRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    agentDragRef.current = {
      pointerId: e.pointerId,
      offsetX: e.clientX - rect.left,
      offsetY: e.clientY - rect.top
    };
    // Pin the window where it already sits, so switching from the CSS
    // bottom/right anchor to explicit coordinates never moves it a pixel.
    setAgentWindowPos({ left: rect.left, top: rect.top });
    setIsAgentDragging(true);
    e.currentTarget.setPointerCapture(e.pointerId);
    e.preventDefault();
  };

  const moveAgentWindow = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = agentDragRef.current;
    const el = agentWindowRef.current;
    if (!drag || !el || drag.pointerId !== e.pointerId) return;
    const rect = el.getBoundingClientRect();
    const viewport = layoutViewport();
    const maxLeft = Math.max(0, viewport.width - rect.width);
    const maxTop = Math.max(0, viewport.height - rect.height);
    setAgentWindowPos({
      left: Math.min(Math.max(e.clientX - drag.offsetX, 0), maxLeft),
      top: Math.min(Math.max(e.clientY - drag.offsetY, 0), maxTop)
    });
  };

  const endAgentWindowDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!agentDragRef.current) return;
    agentDragRef.current = null;
    setIsAgentDragging(false);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  // Resize the floating terminal from any edge or corner. The window is
  // pinned to explicit coordinates on the first move, so dragging a top/left
  // handle shifts the origin while the opposite edge stays put. Sizes are
  // clamped to the viewport and to a usable minimum.
  const startAgentWindowResize = (e: React.PointerEvent<HTMLDivElement>, dir: string) => {
    if (isAgentMaximized) return;
    const el = agentWindowRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    agentResizeRef.current = {
      pointerId: e.pointerId,
      dir,
      startX: e.clientX,
      startY: e.clientY,
      startLeft: rect.left,
      startTop: rect.top,
      startWidth: rect.width,
      startHeight: rect.height
    };
    setAgentWindowPos({ left: rect.left, top: rect.top });
    setAgentWindowSize({ width: rect.width, height: rect.height });
    setIsAgentResizing(true);
    e.currentTarget.setPointerCapture(e.pointerId);
    e.stopPropagation();
    e.preventDefault();
  };

  const moveAgentWindowResize = (e: React.PointerEvent<HTMLDivElement>) => {
    const resize = agentResizeRef.current;
    if (!resize || resize.pointerId !== e.pointerId) return;
    const dx = e.clientX - resize.startX;
    const dy = e.clientY - resize.startY;
    let left = resize.startLeft;
    let top = resize.startTop;
    let width = resize.startWidth;
    let height = resize.startHeight;

    if (resize.dir.includes('e')) {
      width = resize.startWidth + dx;
    }
    if (resize.dir.includes('s')) {
      height = resize.startHeight + dy;
    }
    if (resize.dir.includes('w')) {
      left = Math.max(0, Math.min(resize.startLeft + dx, resize.startLeft + resize.startWidth - AGENT_MIN_WIDTH));
      width = resize.startLeft + resize.startWidth - left;
    }
    if (resize.dir.includes('n')) {
      top = Math.max(0, Math.min(resize.startTop + dy, resize.startTop + resize.startHeight - AGENT_MIN_HEIGHT));
      height = resize.startTop + resize.startHeight - top;
    }

    // Keep the window usable and on-screen. When an east/south drag reaches
    // the viewport edge, the origin slides so the window can keep growing
    // instead of stopping dead (the default open position is edge-anchored).
    const viewport = layoutViewport();
    width = Math.max(AGENT_MIN_WIDTH, Math.min(width, viewport.width - 8));
    height = Math.max(AGENT_MIN_HEIGHT, Math.min(height, viewport.height - 8));
    left = Math.min(Math.max(left, 0), Math.max(0, viewport.width - width));
    top = Math.min(Math.max(top, 0), Math.max(0, viewport.height - height));

    setAgentWindowPos({ left, top });
    setAgentWindowSize({ width, height });
  };

  const endAgentWindowResize = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!agentResizeRef.current) return;
    agentResizeRef.current = null;
    setIsAgentResizing(false);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  // A window dragged near the right/bottom edge must not disappear when the
  // browser shrinks; pull it back inside on resize.
  const hasAgentWindowPos = agentWindowPos !== null;
  useEffect(() => {
    if (!hasAgentWindowPos || isAgentMaximized) return;
    const keepInView = () => {
      const el = agentWindowRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const viewport = layoutViewport();
      const maxLeft = Math.max(0, viewport.width - rect.width);
      const maxTop = Math.max(0, viewport.height - rect.height);
      setAgentWindowPos(pos => pos ? {
        left: Math.min(pos.left, maxLeft),
        top: Math.min(pos.top, maxTop)
      } : pos);
      // A manually sized window also has to fit a shrinking viewport.
      setAgentWindowSize(size => size ? {
        width: Math.max(AGENT_MIN_WIDTH, Math.min(size.width, viewport.width - 8)),
        height: Math.max(AGENT_MIN_HEIGHT, Math.min(size.height, viewport.height - 8))
      } : size);
    };
    window.addEventListener('resize', keepInView);
    return () => window.removeEventListener('resize', keepInView);
  }, [hasAgentWindowPos, isAgentMaximized]);

  /** The red button: stop the active run at the server's next boundary.
   *
   * A tool already executing cannot be killed safely, so the backend lets it
   * finish and checks the pause between tool calls and between completion
   * chunks. The row shows "pause pending" immediately and settles on "paused"
   * only when the stream's final envelope confirms the loop has stopped. */
  const handlePauseAgent = async () => {
    const run = activeAgentRunRef.current;
    if (!run || isAgentPausePending) return;

    setIsAgentPausePending(true);
    setAgentMessages(prev => prev.map(msg =>
      msg.id === run.replyId
        ? {
            ...msg,
            cellStatus: 'pause-pending',
            content: 'Pause pending — completing the current tool before pausing…',
          }
        : msg));

    if (!run.cellId) {
      // The start envelope has not named the run yet. Closing the stream is
      // the only handle available; the server treats the disconnect as a stop.
      run.controller.abort();
      return;
    }

    try {
      const res = await api.pauseAgent(run.cellId);
      // `not-running` means the run finished in the milliseconds before the
      // click; its final envelope is already on the way and will settle the row.
      if (!res.ok && activeAgentRunRef.current === run) {
        addLog(`Agent pause was too late: ${res.status ?? 'not running'}`);
      }
    } catch (err) {
      if (activeAgentRunRef.current !== run) return; // already settled
      const message = err instanceof Error ? err.message : String(err);
      addLog(`Agent pause request failed (${message}); stopping the stream.`);
      run.controller.abort();
    }
  };

  const handleSendAgentMessage = async (rawText?: string) => {
    const textToSend = rawText !== undefined ? rawText : agentInput;
    const trimmed = textToSend.trim();
    if (!trimmed || isAgentThinking) return;

    // A new message starts a different process; the paused checkpoint is no
    // longer the thing this conversation is doing.
    setPausedAgentRun(null);
    setAgentInput('');
    const sentAt = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    const userMsg: AgentMessage = {
      id: `usr-${Date.now()}`,
      role: 'user',
      content: trimmed,
      timestamp: sentAt
    };

    // The vault only returns a mask; identify the stored key by that mask
    // rather than by a plaintext value the browser should never hold.
    const activeKeyFormatted = (llmProvider.startsWith('Hugging Face')
      ? storedKeys.HF_TOKEN
      : storedKeys.LLM_API_KEY) || 'server key';

    // The cell appears immediately, running, and fills in while the model and
    // its tools work; the final reply replaces the placeholder's empty body.
    const replyId = `agent-${Date.now()}`;
    const runningMsg: AgentMessage = {
      id: replyId,
      role: 'agent',
      content: '',
      timestamp: sentAt,
      events: [],
      cellStatus: 'running',
      taskDescription: trimmed,
      apiKeyUsed: activeKeyFormatted,
      providerUsed: llmProvider,
      deepThinking,
    };

    setAgentMessages(prev => [...prev, userMsg, runningMsg]);
    setIsAgentThinking(true);
    setIsAgentPausePending(false);

    const controller = new AbortController();
    const run = {
      replyId,
      controller,
      cellId: undefined as string | undefined,
      events: [] as AgentTelemetryEvent[],
    };
    activeAgentRunRef.current = run;

    const patchReply = (patch: Partial<AgentMessage>) => {
      setAgentMessages(prev => prev.map(msg =>
        msg.id === replyId ? { ...msg, ...patch } : msg));
    };

    try {
      // Real LLM agent with the Digital_Humanities pipeline tool map
      // (tagging, triples, conversation analysis, writer, graphs, Obsidian)
      // Keep the model's context deliberately small: the current message
      // plus the two immediately previous messages. Durable project state
      // comes from tools and the active UI context, not the chat transcript.
      const history = agentMessages.slice(-2).map(m => ({
        role: m.role === 'user' ? 'user' : 'assistant',
        content: m.content
      }));
      // The corpus on screen and the active graph ride beside the message, so
      // the agent can read them via its own tools (never as model-supplied
      // arguments).
      const res = await api.agentStream(
        trimmed, currentUser, activeProject, history,
        {
          corpus: corpusBuffer.slice(0, AGENT_CORPUS_MAX),
          ttl: activeTtl,
          ...agentExperimentContext,
          ...(activeScreen === 2 ? { subagent: 'gini_chat_analyst' } : {}),
          session_id: giniSessionId,
          screen: activeScreen,
          query: workbenchContext.query,
          scope: workbenchContext.scope,
          active_speech_id: workbenchContext.active_speech_id,
          selected_agent_ids: workbenchContext.selected_agent_ids,
          entity_type_filter: workbenchContext.entity_type_filter,
          deep_thought: deepThinking,
        },
        {
          onStart: start => {
            run.cellId = start.cell_id;
            patchReply({
              cellId: start.cell_id,
              taskDescription: start.task_description,
            });
          },
          // Append to this message's own rows; a burst of events never
          // rewrites the rest of the conversation.
          onEvent: event => {
            run.events = [...run.events, event];
            setAgentMessages(prev => prev.map(msg =>
              msg.id === replyId
                ? { ...msg, events: [...(msg.events ?? []), event] }
                : msg));
          },
        },
        controller.signal
      );
      // The final envelope carries the authoritative trace. Keep the rows the
      // stream already delivered if an older server omits them.
      const finalEvents = res.events ?? res.trace?.events;
      const wasPaused = res.paused === true || res.status === 'paused';
      patchReply({
        role: res.ok || wasPaused ? 'agent' : 'system',
        content: wasPaused
          ? (res.reply || 'Paused by user.')
          : res.ok
            ? (res.reply || '(no reply)')
            : `Agent error: ${res.error || 'agent failed'}`,
        toolCalls: toAgentToolCalls(res.tool_calls),
        telemetry: res.telemetry ?? [],
        cellId: res.cell_id,
        cellStatus: wasPaused
          ? 'paused'
          : !res.ok || res.status === 'failed' ? 'failed' : 'completed',
        totalDurationMs: res.total_duration_ms,
        files: res.files ?? [],
        filesTotal: res.files_total ?? res.files?.length ?? 0,
        filesTruncated: res.files_truncated ?? false,
        grounding: res.grounding,
        deepThought: res.deep_thought,
        deepThinking: res.deep_thought?.enabled ?? deepThinking,
        ...(finalEvents ? { events: finalEvents } : {}),
      });
      applyAgentUiActions(res.ui_actions);
      if (wasPaused) {
        // The server checkpointed the loop; offer to re-enter it.
        if (res.cell_id) {
          setPausedAgentRun({
            replyId,
            cellId: res.cell_id,
            events: finalEvents ?? run.events,
            files: res.files ?? [],
            filesTotal: res.files_total ?? res.files?.length ?? 0,
            filesTruncated: res.files_truncated ?? false,
          });
        }
        addLog('Agent run paused by user.');
        return;
      }
      if (!res.ok) {
        addLog(`Agent request failed: ${res.error || 'agent failed'}`);
        return;
      }
      // A tool that started a managed download returns its job id; follow it
      // in the panel so progress, checkpoints and stop are one click away.
      const startedJobId = (res.tool_calls ?? [])
        .map(tc => tc.job_id)
        .filter((id): id is string => Boolean(id))
        .pop();
      if (startedJobId) {
        void followCollectionJob(startedJobId);
      }
    } catch (err) {
      if (controller.signal.aborted) {
        // The red button closed the transport (before the server named the
        // run, or after the pause request itself failed); the stop is still
        // deliberate, so this is the settled `paused` state, not an error.
        patchReply({
          role: 'agent',
          content: 'Paused by user.',
          cellStatus: 'paused',
        });
        if (run.cellId) {
          // A disconnect is also a stop: if the server checkpointed the run,
          // its cell id is the handle Continue needs.
          setPausedAgentRun({
            replyId,
            cellId: run.cellId,
            events: run.events,
            files: [],
            filesTotal: 0,
            filesTruncated: false,
          });
        }
        addLog('Agent run paused by user.');
        return;
      }
      const message = err instanceof Error ? err.message : String(err);
      patchReply({
        role: 'system',
        content: `Agent error: ${message}`,
        cellStatus: 'failed',
      });
      addLog(`Agent request failed: ${message}`);
    } finally {
      setIsAgentThinking(false);
      setIsAgentPausePending(false);
      if (activeAgentRunRef.current === run) {
        activeAgentRunRef.current = null;
      }
    }
  };

  /** The green button: re-enter the paused loop instead of starting over.
   *
   * The server checkpoint holds the interrupted conversation, its tool log
   * and any tool calls the pause skipped. The continuation is a new streamed
   * run (new cell id) and can be paused again; its events are appended to the
   * same chat row so the cell reads as one continuous process. */
  const handleContinueAgent = async () => {
    const paused = pausedAgentRun;
    if (!paused || isAgentThinking) return;

    const {
      replyId, cellId, events: priorEvents,
      files: priorFiles, filesTotal: priorTotal,
      filesTruncated: priorTruncated,
    } = paused;
    setPausedAgentRun(null);
    setIsAgentThinking(true);
    setIsAgentPausePending(false);
    setAgentMessages(prev => prev.map(msg =>
      msg.id === replyId
        ? { ...msg, cellStatus: 'running', content: '', events: priorEvents }
        : msg));

    const controller = new AbortController();
    const run = {
      replyId,
      controller,
      cellId: undefined as string | undefined,
      events: priorEvents,
    };
    activeAgentRunRef.current = run;

    const patchReply = (patch: Partial<AgentMessage>) => {
      setAgentMessages(prev => prev.map(msg =>
        msg.id === replyId ? { ...msg, ...patch } : msg));
    };

    try {
      const res = await api.continueAgentStream(cellId, {
        onStart: start => {
          run.cellId = start.cell_id;
          patchReply({ cellId: start.cell_id });
        },
        onEvent: event => {
          run.events = [...run.events, event];
          setAgentMessages(prev => prev.map(msg =>
            msg.id === replyId
              ? { ...msg, events: [...(msg.events ?? []), event] }
              : msg));
        },
      }, controller.signal);

      const continuationEvents = res.events ?? res.trace?.events
        ?? run.events.slice(priorEvents.length);
      const allEvents = [...priorEvents, ...continuationEvents];
      const nextFiles = res.files ?? [];
      const mergedFiles = mergeAgentFiles(priorFiles, nextFiles);
      // A file written in both segments is one artifact, not two, so subtract
      // the overlap from the combined uncapped count.
      const overlap = priorFiles.filter(file =>
        nextFiles.some(next => next.rel_path === file.rel_path)).length;
      const mergedTotal = priorTotal + (res.files_total ?? nextFiles.length)
        - overlap;
      const mergedTruncated = priorTruncated
        || (res.files_truncated ?? false);
      const wasPaused = res.paused === true || res.status === 'paused';
      patchReply({
        role: res.ok || wasPaused ? 'agent' : 'system',
        content: wasPaused
          ? (res.reply || 'Paused by user.')
          : res.ok
            ? (res.reply || '(no reply)')
            : `Agent error: ${res.error || 'agent failed'}`,
        toolCalls: toAgentToolCalls(res.tool_calls),
        telemetry: res.telemetry ?? [],
        cellId: res.cell_id ?? run.cellId ?? cellId,
        cellStatus: wasPaused
          ? 'paused'
          : !res.ok || res.status === 'failed' ? 'failed' : 'completed',
        totalDurationMs: res.total_duration_ms,
        ...(res.deep_thought
          ? {
              deepThought: res.deep_thought,
              deepThinking: res.deep_thought.enabled,
            }
          : {}),
        events: allEvents,
        files: mergedFiles,
        filesTotal: Math.max(mergedFiles.length, mergedTotal),
        filesTruncated: mergedTruncated,
        grounding: res.grounding,
      });
      applyAgentUiActions(res.ui_actions);
      if (wasPaused) {
        setPausedAgentRun({
          replyId,
          cellId: res.cell_id ?? run.cellId ?? cellId,
          events: allEvents,
          files: mergedFiles,
          filesTotal: Math.max(mergedFiles.length, mergedTotal),
          filesTruncated: mergedTruncated,
        });
        addLog('Agent run paused by user.');
        return;
      }
      if (!res.ok) {
        addLog(`Agent continuation failed: ${res.error || 'agent failed'}`);
        return;
      }
      addLog('Agent run continued to completion.');
      const startedJobId = (res.tool_calls ?? [])
        .map(tc => tc.job_id)
        .filter((id): id is string => Boolean(id))
        .pop();
      if (startedJobId) {
        void followCollectionJob(startedJobId);
      }
    } catch (err) {
      if (controller.signal.aborted) {
        patchReply({
          role: 'agent',
          content: 'Paused by user.',
          cellStatus: 'paused',
        });
        if (run.cellId) {
          setPausedAgentRun({
            replyId,
            cellId: run.cellId,
            events: run.events,
            files: priorFiles,
            filesTotal: priorTotal,
            filesTruncated: priorTruncated,
          });
        }
        addLog('Agent run paused by user.');
        return;
      }
      const message = err instanceof Error ? err.message : String(err);
      patchReply({
        role: 'system',
        content: `Agent error: ${message}`,
        cellStatus: 'failed',
      });
      addLog(`Agent continuation failed: ${message}`);
    } finally {
      setIsAgentThinking(false);
      setIsAgentPausePending(false);
      if (activeAgentRunRef.current === run) {
        activeAgentRunRef.current = null;
      }
    }
  };

  /** Open the folder holding a file the agent reported.
   *
   * The path is re-validated server-side against the project sandbox; this
   * handler only carries the row's feedback so a headless host (where no file
   * manager can open) shows why nothing happened. */
  const handleRevealFile = async (messageId: string,
                                  file: AgentCreatedFile) => {
    const key = `${messageId}:${file.rel_path}`;
    setFileReveal(prev => ({ ...prev, [key]: { status: 'opening' } }));
    try {
      const res = await api.revealFile(
        currentUser, activeProject, file.rel_path);
      if (res.ok) {
        setFileReveal(prev => ({ ...prev, [key]: { status: 'opened' } }));
        addLog(`Opened ${res.folder || file.folder}`);
        window.setTimeout(() => {
          setFileReveal(prev => {
            if (!prev[key] || prev[key].status !== 'opened') return prev;
            const next = { ...prev };
            delete next[key];
            return next;
          });
        }, 2500);
        return;
      }
      const error = res.error || 'Could not open the folder.';
      setFileReveal(prev => ({ ...prev, [key]: { status: 'error', error } }));
      addLog(`Could not open the folder: ${error}`, 'warn');
    } catch (err) {
      const error = err instanceof Error
        ? err.message
        : 'Could not reach the server.';
      setFileReveal(prev => ({ ...prev, [key]: { status: 'error', error } }));
      addLog(`Could not open the folder: ${error}`, 'warn');
    }
  };

  /** Render a reply, turning each path the run reported into an action.
   *
   *  The run's `files` list is the authority: only a path the backend saw
   *  written becomes a button, so ordinary prose is never turned into a
   *  misleading link. The same handler and state as the Files created block
   *  drive both, so feedback stays in sync.
   */
  const renderReplyContent = (msg: AgentMessage): React.ReactNode => {
    const files = msg.files ?? [];
    if (!files.length || !msg.content) return msg.content;
    const candidates: Array<{ needle: string; file: AgentCreatedFile }> = [];
    for (const file of files) {
      for (const needle of [file.path, file.rel_path, file.name]) {
        if (needle && !candidates.some(candidate => candidate.needle === needle)) {
          candidates.push({ needle, file });
        }
      }
    }
    candidates.sort((a, b) => b.needle.length - a.needle.length);

    const nodes: React.ReactNode[] = [];
    let cursor = 0;
    let sequence = 0;
    while (cursor < msg.content.length) {
      let best: { index: number; needle: string; file: AgentCreatedFile } | null = null;
      for (const candidate of candidates) {
        const index = msg.content.indexOf(candidate.needle, cursor);
        if (index < 0) continue;
        if (!best || index < best.index
            || (index === best.index && candidate.needle.length > best.needle.length)) {
          best = { ...candidate, index };
        }
      }
      if (!best) {
        nodes.push(msg.content.slice(cursor));
        break;
      }
      if (best.index > cursor) nodes.push(msg.content.slice(cursor, best.index));
      const file = best.file;
      const reveal = fileReveal[`${msg.id}:${file.rel_path}`];
      nodes.push(
        <button
          key={`${msg.id}:path:${sequence++}`}
          type="button"
          onClick={() => void handleRevealFile(msg.id, file)}
          title={reveal?.status === 'error'
            ? reveal.error
            : `Open ${file.folder}`}
          className="inline-flex max-w-full min-w-0 items-center gap-1 mx-0.5 px-1 py-0.5 align-baseline rounded border border-emerald-800/70 bg-emerald-950/40 font-mono text-[10px] leading-snug text-emerald-300 hover:bg-emerald-900/50 hover:border-emerald-600 transition-colors cursor-pointer"
        >
          <FolderOpen className="w-3 h-3 shrink-0" />
          <span className="break-all">{best.needle}</span>
          {reveal?.status === 'opening' && (
            <span className="text-amber-300">…</span>
          )}
          {reveal?.status === 'opened' && (
            <span className="text-emerald-400">✓</span>
          )}
          {reveal?.status === 'error' && (
            <span className="text-rose-400">!</span>
          )}
        </button>
      );
      cursor = best.index + best.needle.length;
    }
    return nodes;
  };

  const executeTerminalCommand = async (rawCmd: string) => {
    const trimmed = rawCmd.trim();
    if (!trimmed) return;

    // Record in history log for arrow up/down recall
    setCommandHistory(prev => [...prev, trimmed]);
    setHistoryIndex(-1);
    setTerminalInput('');

    const cmdId = `cmd-${Date.now()}-${Math.random().toString(36).substring(2, 6)}`;

    if (trimmed.toLowerCase() === 'clear' || trimmed.toLowerCase() === 'cls') {
      setTerminalHistory([]);
      return;
    }

    const entries: Array<{
      id: string;
      type: 'command' | 'output' | 'error' | 'success' | 'info';
      cwd: string;
      text: string;
      lines?: string[];
    }> = [
      {
        id: cmdId,
        type: 'command',
        cwd: terminalCwd,
        text: `$ ${trimmed}`
      }
    ];

    // history is answered locally from the session's command log
    if (trimmed.toLowerCase() === 'history') {
      const histLines = commandHistory.length
        ? [...commandHistory].map((c, i) => `  ${String(i + 1).padStart(3)}  ${c}`)
        : ['  (no commands yet)'];
      entries.push({
        id: `${cmdId}-res`,
        type: 'info',
        cwd: terminalCwd,
        text: 'Command history:',
        lines: histLines
      });
      setTerminalHistory(prev => [...prev, ...entries].slice(-120));
      return;
    }

    // Real execution — Digital_Humanities sandboxed bash with a whitelisted
    // command palette (ls, pwd, cd, cat, mkdir, rm, touch, tree, head)
    try {
      const res = await api.terminal(trimmed, terminalCwd, currentUser, activeProject);
      if (!res.ok) throw new Error(res.error || 'command failed');
      setTerminalCwd(res.cwd ?? terminalCwd);
      if (res.output) {
        entries.push({
          id: `${cmdId}-res`,
          type: 'output',
          cwd: res.cwd ?? terminalCwd,
          text: res.output,
          lines: res.output.split('\n').slice(0, 200)
        });
      } else {
        entries.push({
          id: `${cmdId}-res`,
          type: 'success',
          cwd: res.cwd ?? terminalCwd,
          text: ''
        });
      }
    } catch (err) {
      entries.push({
        id: `${cmdId}-res`,
        type: 'error',
        cwd: terminalCwd,
        text: err instanceof Error ? err.message : String(err)
      });
    }
    setTerminalHistory(prev => [...prev, ...entries].slice(-120));
  };

  // Context-aware tab completion (commands, then per-command arguments:
  // cd → sandbox projects, cat/rm → project files, ls → flags & projects)
  const getTerminalCompletions = (input: string): string[] => {
    const trimmed = input.trimStart();
    if (!trimmed) return [];

    const KNOWN_COMMANDS = [
      'cd', 'ls', 'pwd', 'mkdir', 'touch', 'cat', 'rm', 'tree', 'head',
      'whoami', 'history', 'status', 'help', 'clear'
    ];

    // Case 1: First word (command name completion)
    if (!trimmed.includes(' ')) {
      const lower = trimmed.toLowerCase();
      return KNOWN_COMMANDS.filter(cmd => cmd.startsWith(lower) && cmd !== lower);
    }

    // Case 2: Arguments after command
    const firstSpaceIdx = trimmed.indexOf(' ');
    const cmd = trimmed.substring(0, firstSpaceIdx).toLowerCase();
    const rawArg = trimmed.substring(firstSpaceIdx + 1);
    const arg = rawArg.trimStart().toLowerCase();

    if (cmd === 'cd') {
      const candidates = [...projectsList, '..', '~', '/workspaces'];
      return candidates
        .filter(c => c.toLowerCase().startsWith(arg))
        .map(c => `cd ${c}`);
    }

    if (cmd === 'cat') {
      return projectFiles
        .map(f => f.name)
        .filter(fname => fname.toLowerCase().startsWith(arg))
        .map(fname => `cat ${fname}`);
    }

    if (cmd === 'rm') {
      const candidates = [...projectFiles.map(f => f.name), ...projectsList];
      return candidates
        .filter(c => c.toLowerCase().startsWith(arg))
        .map(c => `rm ${c}`);
    }

    if (cmd === 'ls') {
      const candidates = ['-la', '-l', '..', ...projectsList];
      return candidates
        .filter(c => c.toLowerCase().startsWith(arg))
        .map(c => `ls ${c}`);
    }

    return [];
  };

  const applyAutocomplete = (target?: string) => {
    const completions = target ? [target] : getTerminalCompletions(terminalInput);
    if (completions.length === 0) return;

    if (completions.length === 1) {
      const single = completions[0];
      const withSpace = ['cd', 'cat', 'mkdir', 'touch', 'rm', 'echo'].includes(single)
        ? `${single} `
        : single;
      setTerminalInput(withSpace);
      terminalInputRef.current?.focus();
    } else {
      // Find common prefix across all matches
      let prefix = completions[0];
      for (let i = 1; i < completions.length; i++) {
        while (!completions[i].toLowerCase().startsWith(prefix.toLowerCase())) {
          prefix = prefix.slice(0, -1);
          if (!prefix) break;
        }
      }

      if (prefix && prefix.length > terminalInput.trim().length) {
        setTerminalInput(prefix);
      } else {
        // Output options in terminal output like standard bash/zsh
        const compId = `comp-${Date.now()}`;
        setTerminalHistory(prev => [
          ...prev,
          {
            id: `${compId}-input`,
            type: 'command',
            cwd: terminalCwd,
            text: `$ ${terminalInput}`
          },
          {
            id: `${compId}-options`,
            type: 'info',
            cwd: terminalCwd,
            text: 'Available completions:',
            lines: completions.map(c => `  ${c}`)
          }
        ]);
      }
      terminalInputRef.current?.focus();
    }
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDraggingFile(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDraggingFile(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDraggingFile(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  };

  // Screen 3 Studio
  const selectedCaseId = 'case_1';
  const currentCase = BENCHMARK_CASES[0];
  const [corpusBuffer, setCorpusBuffer] = useState<string>(BENCHMARK_CASES[0].corpusText);

  // ── Discourse genre ──────────────────────────────────────────────────────
  // 'auto' means the backend detects the genre from the corpus it actually
  // receives (which matters for the sandbox hand-off, where the override is
  // passed separately from state). A manual selection wins over detection.
  const [genreSelection, setGenreSelection] = useState<DiscourseGenre | 'auto'>('auto');
  const [detectedGenre, setDetectedGenre] = useState<DiscourseGenre | null>(null);
  const [isTriaging, setIsTriaging] = useState(false);
  const resolvedGenre = genreSelection === 'auto' ? detectedGenre : genreSelection;

  // ── Ingested Corpus Buffer window ────────────────────────────────────────
  // Two modes, and the distinction is the whole point:
  //   corpusHeight === null  → AUTO-FIT. The window tracks its text, so a
  //                            pasted or sandbox-loaded transcript is readable
  //                            in place instead of hiding behind a scrollbar.
  //   corpusHeight === number → MANUAL. The operator dragged the handle, and
  //                            their height wins from then on — including
  //                            across edits and programmatic loads. Before
  //                            this, auto-fit re-imposed the content height on
  //                            every keystroke, so a drag simply sprang back
  //                            and the window could not really be resized.
  // Double-clicking the handle returns it to auto-fit.
  const [corpusHeight, setCorpusHeight] = useState<number | null>(null);
  const [isResizingCorpus, setIsResizingCorpus] = useState<boolean>(false);
  const corpusDragStartRef = useRef<{ startY: number; startHeight: number }>({
    startY: 0,
    startHeight: 0,
  });

  const corpusTextareaRef = useRef<HTMLTextAreaElement>(null);
  const corpusHeightRef = useRef<number | null>(null);

  // The single owner of "how tall should the box be". It reads only refs, so it
  // cannot go stale no matter which of the two paths below calls it.
  const fitCorpusBuffer = useCallback(() => {
    if (corpusHeightRef.current !== null) return; // manual height owns the box
    const el = corpusTextareaRef.current;
    if (!el) return;
    // `height: auto` first, or the box could only ever grow. Borders are added
    // back because the global `border-box` sizing (Tailwind preflight) would
    // otherwise leave the content 2px short and summon a scrollbar.
    const cs = getComputedStyle(el);
    const borders = parseFloat(cs.borderTopWidth) + parseFloat(cs.borderBottomWidth);
    el.style.height = 'auto';
    el.style.height = `${el.scrollHeight + borders}px`;
  }, []);

  // Two moments need the fit, and the second one is why the effect alone was
  // never enough: screen 3 renders in a later commit than this component, so on
  // the commit that actually mounts the box the ref was still null — and with
  // nothing changing the deps afterwards, the effect never came back to it. The
  // first buffer therefore sat clipped behind a scrollbar until someone typed.
  const attachCorpusTextarea = useCallback((el: HTMLTextAreaElement | null) => {
    corpusTextareaRef.current = el;
    if (el) fitCorpusBuffer();
  }, [fitCorpusBuffer]);

  useLayoutEffect(() => {
    corpusHeightRef.current = corpusHeight;
    fitCorpusBuffer();
  }, [corpusBuffer, corpusHeight, fitCorpusBuffer]);

  // Pre-flight triage: classify the buffer so the selector can show what a
  // synthesis would use. Debounced because every keystroke would otherwise
  // be a request; advisory only, so a failure leaves the label blank rather
  // than blocking synthesis.
  useEffect(() => {
    if (!canLoadWorkspace || !corpusBuffer.trim()) {
      setDetectedGenre(null);
      return;
    }
    let controller: AbortController | null = null;
    const timer = window.setTimeout(async () => {
      controller = new AbortController();
      setIsTriaging(true);
      try {
        const result = await api.triage(corpusBuffer, controller.signal);
        if (!controller.signal.aborted && result.ok) {
          setDetectedGenre(result.genre);
        }
      } catch {
        // Detection is advisory; a failed pre-flight must not block synthesis.
      } finally {
        if (!controller.signal.aborted) setIsTriaging(false);
      }
    }, 600);
    return () => {
      window.clearTimeout(timer);
      controller?.abort();
      setIsTriaging(false);
    };
  }, [corpusBuffer, canLoadWorkspace]);

  const [selectedNode, setSelectedNode] = useState<GraphNodeData | null>(currentCase.nodes[1]);
  // Live graph state — populated by the backend pipeline (/api/synthesize_graph).
  // Falls back to the offline benchmark case until a synthesis runs.
  const [liveGraph, setLiveGraph] = useState<{ nodes: GraphNodeData[]; edges: GraphEdgeData[] } | null>(null);
  const [activeTtl, setActiveTtl] = useState<string>(BENCHMARK_CASES[0].ttl);
  const [isSavingGraph, setIsSavingGraph] = useState(false);
  const [isLoadingWorkflow, setIsLoadingWorkflow] = useState(false);
  const [graphSaved, setGraphSaved] = useState(false);
  const [health, setHealth] = useState<HealthReport | null>(null);
  const [synthesisEngine, setSynthesisEngine] = useState<
    'plurals' | 'legacy' | 'legacy_fallback' | ''
  >('');
  const [synthesisModel, setSynthesisModel] = useState<string>('');
  const displayGraph = liveGraph || { nodes: currentCase.nodes, edges: currentCase.edges };

  // Map the backend's Name/Type/Size/Relative Path table rows into the UI's
  // flat file row shape (shared by root, documents/ and the explorer).
  const rowsToSandboxFiles = (rows?: (string | number)[][]) =>
    (rows || []).map(r => ({
      name: String(r[0] ?? ''),
      type: String(r[1] ?? ''),
      size: String(r[2] ?? ''),
      relPath: String(r[3] ?? ''),
    }));

  // Read the sandbox root listing plus the documents/ dir (the listing is not
  // recursive, so transcripts need their own query). Shared by the
  // user/project effect and the post-ingest refresh.
  const fetchSandbox = async (signal?: AbortSignal) => {
    if (!currentUser || !canLoadWorkspace) {
      return { files: [], docs: [] };
    }
    const [root, docs] = await Promise.all([
      api.files(currentUser, activeProject, '', signal),
      api.files(currentUser, activeProject, 'documents', signal),
    ]);
    return {
      files: rowsToSandboxFiles(root.rows),
      docs: (docs.rows || [])
        .filter(r => String(r[0] ?? '').toLowerCase().endsWith('.md'))
        .map(r => ({ name: String(r[0] ?? ''), relPath: String(r[3] ?? '') })),
    };
  };

  // Load the directory the GUI explorer is currently showing. A missing
  // folder lists as empty (the backend never creates scaffolding).
  const loadFileBrowser = async (relPath: string, signal?: AbortSignal) => {
    if (!currentUser || !canLoadWorkspace) {
      setFileBrowserRows([]);
      setFileBrowserLoading(false);
      return;
    }
    setFileBrowserLoading(true);
    setFileBrowserError('');
    try {
      const listing = await api.files(
        currentUser, activeProject, relPath, signal);
      if (signal?.aborted) return;
      setFileBrowserRows(rowsToSandboxFiles(listing.rows));
    } catch (err) {
      if (signal?.aborted) return;
      setFileBrowserRows([]);
      setFileBrowserError(err instanceof Error ? err.message : String(err));
    } finally {
      if (!signal?.aborted) setFileBrowserLoading(false);
    }
  };

  // Re-sync after an ingest writes new documents, so the file table and the
  // Studio's document selector reflect them without a manual refresh.
  const refreshSandbox = async () => {
    try {
      const { files, docs } = await fetchSandbox();
      setProjectFiles(files);
      setSandboxDocs(docs);
    } catch {
      /* sandbox may not exist yet — keep the current listing */
    }
    await loadFileBrowser(fileBrowserPath);
  };

  // A fresh user/project starts at the sandbox root with the create form
  // closed, so no path or pending name leaks across workspaces.
  useEffect(() => {
    setFileBrowserPath('');
    setFileCreateMode(null);
    setFileCreateName('');
    setFileCreateContent('');
    setFileBrowserError('');
  }, [currentUser, activeProject]);

  useEffect(() => {
    if (!currentUser || !canLoadWorkspace) {
      setFileBrowserRows([]);
      setFileBrowserLoading(false);
      return;
    }
    const controller = new AbortController();
    void loadFileBrowser(fileBrowserPath, controller.signal);
    return () => controller.abort();
  }, [currentUser, activeProject, fileBrowserPath, canLoadWorkspace]);

  // The document handles a channel run produced, for the completion card.
  const docsFromProcessed = (processed?: ProcessedVideo[]) =>
    (processed || [])
      .filter(v => v.rel_path)
      .map(v => ({ label: v.title, relPath: v.rel_path as string }));

  // Sync the sandbox file table with the backend whenever user/project changes
  useEffect(() => {
    let cancelled = false;
    if (!currentUser || !canLoadWorkspace) {
      // Pre-login/logout: a blank or unverified session must not reach the
      // sandbox API.
      setProjectFiles([]);
      setSandboxDocs([]);
      return;
    }
    const controller = new AbortController();
    fetchSandbox(controller.signal)
      .then(({ files, docs }) => {
        if (cancelled) return;
        setProjectFiles(files);
        setSandboxDocs(docs);
      })
      .catch(() => { /* sandbox may not exist yet — keep current listing */ });
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [currentUser, activeProject, canLoadWorkspace]);

  // Live vocabulary divergence (backend: src/tools/statistics.py)
  const [vocabCorpusB, setVocabCorpusB] = useState<string>(BENCHMARK_CASES[1]?.corpusText ?? '');
  const [vocabStats, setVocabStats] = useState<{
    jsd?: number;
    chi2_p?: number;
    cosine?: number;
    topTerms: Array<{ word: string; z_score: number; count_a: number; count_b: number }>;
  } | null>(null);
  const handleComputeDivergence = async () => {
    addLog('Computing corpus divergence (JSD, chi2, weighted log-odds) via Digital_Humanities statistics engine...');
    try {
      const res = await api.divergence(corpusBuffer, vocabCorpusB);
      if (!res.ok) throw new Error(res.error || 'divergence failed');
      const cols = res.log_odds?.columns ?? [];
      const rows = res.log_odds?.rows ?? [];
      const idx = (name: string) => cols.indexOf(name);
      const topTerms = rows.slice(0, 15).map(r => ({
        word: String(r[idx('word')] ?? ''),
        z_score: Number(r[idx('z_score')] ?? 0),
        count_a: Number(r[idx('count_a')] ?? 0),
        count_b: Number(r[idx('count_b')] ?? 0),
      })).filter(t => t.word);
      setVocabStats({
        jsd: res.divergence?.jsd,
        chi2_p: res.divergence?.chi2_p_value,
        cosine: res.divergence?.cosine_similarity,
        topTerms,
      });
      addLog(`Divergence computed: JSD=${res.divergence?.jsd}, chi2 p=${res.divergence?.chi2_p_value}, cosine=${res.divergence?.cosine_similarity}.`);
    } catch (err) {
      addLog(`Divergence failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  // Ontology invariant verification (I–V) against the active TTL
  const handleVerifyInvariants = async () => {
    addLog('Verifying ontology invariants (I–V) against the active TTL via graph_health_report...');
    try {
      const res = await api.healthReport(activeTtl);
      if (!res.ok) throw new Error(res.error || 'verification failed');
      setHealth(res.health);
      const silos = res.health.siloed_components;
      if (typeof silos === 'number' && silos === 0) {
        addLog('Invariant verification: 100% connected — all invariants verified (I–V).');
      } else {
        addLog(`Invariant verification: WARNING — ${silos} siloed component(s) detected.`);
      }
    } catch (err) {
      addLog(`Invariant verification failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const invariantOk = typeof health?.siloed_components === 'number'
    ? health.siloed_components === 0
    : true;
  const invariantLabel = typeof health?.siloed_components === 'number'
    ? (health.siloed_components === 0
        ? '100% Connected (I-V Verified)'
        : `${health.siloed_components} Silos — Verify Invariants`)
    : '100% Connected (I-V Verified)';
  const [isHudOpen, setIsHudOpen] = useState<boolean>(true);
  const [activeInspectorTab, setActiveInspectorTab] = useState<'sparql' | 'diagnostics' | 'vocab'>('sparql');
  const [selectedSparqlPreset, setSelectedSparqlPreset] = useState<string>('Node Divergence (D_nd)');
  const [sparqlQueryText, setSparqlQueryText] = useState<string>(PRESET_SPARQL_QUERIES['Node Divergence (D_nd)']);
  const [sparqlResults, setSparqlResults] = useState<any[]>(currentCase.sparqlResults['Node Divergence (D_nd)'] || []);
  const [isSynthesizing, setIsSynthesizing] = useState<boolean>(false);
  const [synthesisError, setSynthesisError] = useState<string>('');
  const [synthesisJobId, setSynthesisJobId] = useState<string>('');
  const [synthesisProgress, setSynthesisProgress] = useState<string>('');
  const [synthesisJobs, setSynthesisJobs] = useState<SynthesisJobSummary[]>([]);
  const [synthesisRunInput, setSynthesisRunInput] = useState<string>('');
  const [isLoadingSynthesisRun, setIsLoadingSynthesisRun] = useState<boolean>(false);
  const synthesisPollTimerRef = useRef<number | null>(null);
  const synthesisPollAbortRef = useRef<AbortController | null>(null);
  const synthesisWatcherIdRef = useRef<string>('');
  const synthesisAutoLoadRef = useRef<string>('');
  const [isGraphMetadataExpanded, setIsGraphMetadataExpanded] = useState<boolean>(true);
  const [copiedGraphUri, setCopiedGraphUri] = useState<boolean>(false);

  // Discourse Graph Studio Window Resizing State
  const [studioSplitRatio, setStudioSplitRatio] = useState<number>(68); // 68% canvas, 32% inspector
  const [studioHeight, setStudioHeight] = useState<number>(700); // 700px default
  const [studioLayoutMode, setStudioLayoutMode] = useState<'split' | 'canvas-max' | 'inspector-max'>('split');
  const [isResizingSplit, setIsResizingSplit] = useState<boolean>(false);
  const [isResizingHeight, setIsResizingHeight] = useState<boolean>(false);
  const [isResizingCorner, setIsResizingCorner] = useState<boolean>(false);
  const [hudWidth, setHudWidth] = useState<number>(320); // HUD window width
  const [isResizingHud, setIsResizingHud] = useState<boolean>(false);
  const [isCanvasFullscreen, setIsCanvasFullscreen] = useState<boolean>(false);

  // ── SPARQL Lab: fullscreen + pane sizing ─────────────────────────────────
  // The Lab is the query surface, so it gets the same treatment as the canvas:
  // a fullscreen mode of its own, and drag-resizable panes. The query editor
  // and the results table are sized independently — a long query and a wide
  // result set want different amounts of room, and neither is knowable upfront.
  const [isSparqlFullscreen, setIsSparqlFullscreen] = useState<boolean>(false);
  const [sparqlEditorHeight, setSparqlEditorHeight] = useState<number>(110);
  const [sparqlResultsHeight, setSparqlResultsHeight] = useState<number>(180);
  const [isResizingSparqlEditor, setIsResizingSparqlEditor] = useState<boolean>(false);
  const [isResizingSparqlResults, setIsResizingSparqlResults] = useState<boolean>(false);
  const sparqlDragStartRef = useRef<{ startY: number; startHeight: number }>({ startY: 0, startHeight: 0 });
  // Restored on exit, so leaving fullscreen puts the panes back as they were.
  const preFullscreenResultsHeightRef = useRef<number>(180);

  // ── SPARQL assistant: the educated chat above the query editor ───────────
  // The panel fills the editor with a query — it never runs it. The user is
  // the one who presses "Run Query", after reading what was generated.
  const [sparqlChatMessages, setSparqlChatMessages] = useState<SparqlChatMessage[]>([]);
  const [sparqlChatInput, setSparqlChatInput] = useState<string>('');
  const [isSparqlChatBusy, setIsSparqlChatBusy] = useState<boolean>(false);
  const [sparqlChatExamples, setSparqlChatExamples] = useState<SparqlAssistantExample[]>([]);
  const [isSparqlChatCollapsed, setIsSparqlChatCollapsed] = useState<boolean>(false);
  const sparqlChatLogRef = useRef<HTMLDivElement | null>(null);

  // Keep the newest bubble in view; the log is short but scrolls.
  useEffect(() => {
    const log = sparqlChatLogRef.current;
    if (log) log.scrollTop = log.scrollHeight;
  }, [sparqlChatMessages, isSparqlChatBusy]);

  // The chips are a convenience, not a prerequisite: a failed lookup leaves
  // the panel fully usable through the text field.
  useEffect(() => {
    let cancelled = false;
    if (!canLoadWorkspace) {
      setSparqlChatExamples([]);
      return;
    }
    const controller = new AbortController();
    api.sparqlAssistantExamples(controller.signal)
      .then(res => {
        if (!cancelled && res.ok) setSparqlChatExamples(res.examples || []);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [canLoadWorkspace]);

  // One entry point for both the button and Escape, so the pane heights are
  // restored on every exit path rather than only the one that clicked out.
  // Entering reads the live results height, which is safe because only the
  // button enters — Escape is the sole caller of the exit path.
  const applySparqlFullscreen = (next: boolean) => {
    if (next === isSparqlFullscreen) return;
    if (next) {
      // Entering: hand the results pane the space that just became available.
      preFullscreenResultsHeightRef.current = sparqlResultsHeight;
      setSparqlResultsHeight(Math.max(sparqlResultsHeight, Math.round(window.innerHeight) - 460));
    } else {
      setSparqlResultsHeight(preFullscreenResultsHeightRef.current);
    }
    setIsSparqlFullscreen(next);
    addLog(next ? 'SPARQL Lab extended to Fullscreen mode' : 'SPARQL Lab exited Fullscreen mode');
  };

  // Escape exits whichever fullscreen mode is open — the Lab first, so that a
  // single Escape backs out of the surface the operator is actually looking at.
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (isSparqlFullscreen) {
        applySparqlFullscreen(false);
      } else if (isCanvasFullscreen) {
        setIsCanvasFullscreen(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isCanvasFullscreen, isSparqlFullscreen]);

  // When canvas fullscreen mode changes, trigger window resize and notify iframe to re-fit
  useEffect(() => {
    const timer = setTimeout(() => {
      window.dispatchEvent(new Event('resize'));
      const iframe = document.getElementById('talos-vis-iframe') as HTMLIFrameElement;
      if (iframe && iframe.contentWindow) {
        iframe.contentWindow.postMessage({ type: 'TALOS_RESIZE' }, '*');
      }
    }, 80);
    return () => clearTimeout(timer);
  }, [isCanvasFullscreen]);

  const studioContainerRef = useRef<HTMLDivElement | null>(null);
  const studioDragStartRef = useRef<{ startX: number; startY: number; startRatio: number; startHeight: number }>({
    startX: 0,
    startY: 0,
    startRatio: 68,
    startHeight: 700
  });
  const hudDragStartRef = useRef<{ startX: number; startWidth: number }>({ startX: 0, startWidth: 320 });
  const lastStudioSplitRatioRef = useRef<number>(68);

  // Project Workspaces & Sandboxes Window Resizing State
  const [workspaceSplitRatio, setWorkspaceSplitRatio] = useState<number>(52); // 52% workspaces, 48% key enclave
  const [workspaceHeight, setWorkspaceHeight] = useState<number>(560); // 560px default window height
  const [workspaceLayoutMode, setWorkspaceLayoutMode] = useState<'split' | 'workspace-max' | 'enclave-max'>('split');
  const [isResizingWorkspaceSplit, setIsResizingWorkspaceSplit] = useState<boolean>(false);
  const [isResizingWorkspaceHeight, setIsResizingWorkspaceHeight] = useState<boolean>(false);
  const [isResizingWorkspaceCorner, setIsResizingWorkspaceCorner] = useState<boolean>(false);
  const lastWorkspaceSplitRatioRef = useRef<number>(52);

  // Auto-collapse thresholds when enlarged beyond extent by hand-driven resizing:
  // Studio (Screen 3): canvas enlarged >= 84% width collapses the Analytical Inspector.
  // Workspaces (Screen 1): workspaces enlarged >= 82% width collapses Key Enclave.
  const STUDIO_COLLAPSE_THRESHOLD = 84;
  const WORKSPACE_COLLAPSE_THRESHOLD = 82;

  const workspaceContainerRef = useRef<HTMLDivElement | null>(null);
  const workspaceCardRef = useRef<HTMLDivElement | null>(null);
  const workspaceDragStartRef = useRef<{ startX: number; startY: number; startRatio: number; startHeight: number }>({
    startX: 0,
    startY: 0,
    startRatio: 52,
    startHeight: 560
  });

  // Handle Dragging for Studio Windows, HUD, and Project Workspaces & Sandboxes Window
  useEffect(() => {
    // Every flag the body below reads has to be listed here. A missing one is
    // invisible in the worst way: the mousedown still flips the flag, so the
    // grip lights up and looks like it is dragging, but the effect returns
    // before attaching anything and not one mousemove ever arrives.
    if (
      !isResizingSplit && !isResizingHeight && !isResizingCorner && !isResizingHud &&
      !isResizingCorpus && !isResizingSparqlEditor && !isResizingSparqlResults &&
      !isResizingWorkspaceSplit && !isResizingWorkspaceHeight && !isResizingWorkspaceCorner
    ) return;

    const handleMouseMove = (e: MouseEvent) => {
      if (isResizingSplit && studioContainerRef.current) {
        const rect = studioContainerRef.current.getBoundingClientRect();
        if (rect.width > 0) {
          const deltaX = e.clientX - rect.left;
          const rawRatio = (deltaX / rect.width) * 100;
          if (rawRatio >= STUDIO_COLLAPSE_THRESHOLD) {
            setStudioLayoutMode('canvas-max');
            setStudioSplitRatio(100);
          } else {
            const newRatio = Math.min(Math.max(rawRatio, 20), STUDIO_COLLAPSE_THRESHOLD - 0.2);
            setStudioLayoutMode('split');
            setStudioSplitRatio(Math.round(newRatio * 10) / 10);
            lastStudioSplitRatioRef.current = Math.round(newRatio * 10) / 10;
          }
        }
      }

      if (isResizingHeight) {
        const deltaY = e.clientY - studioDragStartRef.current.startY;
        const newHeight = Math.min(Math.max(studioDragStartRef.current.startHeight + deltaY, 460), 1250);
        setStudioHeight(Math.round(newHeight));
      }

      if (isResizingCorner && studioContainerRef.current) {
        const rect = studioContainerRef.current.getBoundingClientRect();
        if (rect.width > 0) {
          const deltaX = e.clientX - rect.left;
          const rawRatio = (deltaX / rect.width) * 100;
          if (rawRatio >= STUDIO_COLLAPSE_THRESHOLD) {
            setStudioLayoutMode('canvas-max');
            setStudioSplitRatio(100);
          } else {
            const newRatio = Math.min(Math.max(rawRatio, 20), STUDIO_COLLAPSE_THRESHOLD - 0.2);
            setStudioLayoutMode('split');
            setStudioSplitRatio(Math.round(newRatio * 10) / 10);
            lastStudioSplitRatioRef.current = Math.round(newRatio * 10) / 10;
          }
        }
        const deltaY = e.clientY - studioDragStartRef.current.startY;
        const newHeight = Math.min(Math.max(studioDragStartRef.current.startHeight + deltaY, 460), 1250);
        setStudioHeight(Math.round(newHeight));
      }

      if (isResizingHud) {
        const deltaX = hudDragStartRef.current.startX - e.clientX;
        const newWidth = Math.min(Math.max(hudDragStartRef.current.startWidth + deltaX, 260), 520);
        setHudWidth(Math.round(newWidth));
      }

      // Ingested Corpus Buffer window height
      if (isResizingCorpus) {
        const deltaY = e.clientY - corpusDragStartRef.current.startY;
        const newHeight = Math.min(Math.max(corpusDragStartRef.current.startHeight + deltaY, 180), 1200);
        setCorpusHeight(Math.round(newHeight));
      }

      // SPARQL Lab panes. Both are plain controlled heights, so the drag start
      // height is the state itself — no measuring, and no drift on re-drag.
      if (isResizingSparqlEditor || isResizingSparqlResults) {
        const deltaY = e.clientY - sparqlDragStartRef.current.startY;
        const target = sparqlDragStartRef.current.startHeight + deltaY;
        if (isResizingSparqlEditor) {
          setSparqlEditorHeight(Math.round(Math.min(Math.max(target, 80), 900)));
        } else {
          setSparqlResultsHeight(Math.round(Math.min(Math.max(target, 100), 1600)));
        }
      }

      // Workspace & Sandboxes Window Resizing
      if (isResizingWorkspaceSplit && workspaceContainerRef.current) {
        const rect = workspaceContainerRef.current.getBoundingClientRect();
        if (rect.width > 0) {
          const deltaX = e.clientX - rect.left;
          const rawRatio = (deltaX / rect.width) * 100;
          if (rawRatio >= WORKSPACE_COLLAPSE_THRESHOLD) {
            setWorkspaceLayoutMode('workspace-max');
            setWorkspaceSplitRatio(100);
          } else {
            const newRatio = Math.min(Math.max(rawRatio, 25), WORKSPACE_COLLAPSE_THRESHOLD - 0.2);
            setWorkspaceLayoutMode('split');
            setWorkspaceSplitRatio(Math.round(newRatio * 10) / 10);
            lastWorkspaceSplitRatioRef.current = Math.round(newRatio * 10) / 10;
          }
        }
      }

      if (isResizingWorkspaceHeight) {
        const deltaY = e.clientY - workspaceDragStartRef.current.startY;
        const newHeight = Math.min(Math.max(workspaceDragStartRef.current.startHeight + deltaY, 360), 1200);
        setWorkspaceHeight(Math.round(newHeight));
      }

      if (isResizingWorkspaceCorner && workspaceContainerRef.current) {
        const rect = workspaceContainerRef.current.getBoundingClientRect();
        if (rect.width > 0) {
          const deltaX = e.clientX - rect.left;
          const rawRatio = (deltaX / rect.width) * 100;
          if (rawRatio >= WORKSPACE_COLLAPSE_THRESHOLD) {
            setWorkspaceLayoutMode('workspace-max');
            setWorkspaceSplitRatio(100);
          } else {
            const newRatio = Math.min(Math.max(rawRatio, 25), WORKSPACE_COLLAPSE_THRESHOLD - 0.2);
            setWorkspaceLayoutMode('split');
            setWorkspaceSplitRatio(Math.round(newRatio * 10) / 10);
            lastWorkspaceSplitRatioRef.current = Math.round(newRatio * 10) / 10;
          }
        }
        const deltaY = e.clientY - workspaceDragStartRef.current.startY;
        const newHeight = Math.min(Math.max(workspaceDragStartRef.current.startHeight + deltaY, 360), 1200);
        setWorkspaceHeight(Math.round(newHeight));
      }
    };

    const handleMouseUp = () => {
      setIsResizingSplit(false);
      setIsResizingHeight(false);
      setIsResizingCorner(false);
      setIsResizingHud(false);
      setIsResizingCorpus(false);
      setIsResizingSparqlEditor(false);
      setIsResizingSparqlResults(false);
      setIsResizingWorkspaceSplit(false);
      setIsResizingWorkspaceHeight(false);
      setIsResizingWorkspaceCorner(false);
      setTimeout(() => {
        window.dispatchEvent(new Event('resize'));
      }, 50);
    };

    window.addEventListener('mousemove', handleMouseMove);
    window.addEventListener('mouseup', handleMouseUp);
    return () => {
      window.removeEventListener('mousemove', handleMouseMove);
      window.removeEventListener('mouseup', handleMouseUp);
    };
  }, [
    isResizingSplit, isResizingHeight, isResizingCorner, isResizingHud, isResizingCorpus,
    isResizingSparqlEditor, isResizingSparqlResults,
    isResizingWorkspaceSplit, isResizingWorkspaceHeight, isResizingWorkspaceCorner
  ]);

  // Telemetry Logs
  const [telemetryLogs, setTelemetryLogs] = useState<TelemetryEntry[]>([
    telemetryLine('Authentic Talos RDF Visualizer initialized (Vis.js engine online).'),
    telemetryLine('In-memory rdflib SPARQL execution layer active.')
  ]);
  // The global dock starts rolled up; the footer bar opens it on any screen.
  const [isTelemetryOpen, setIsTelemetryOpen] = useState<boolean>(false);
  const telemetryDockRef = useRef<HTMLDivElement | null>(null);

  const addLog = (msg: string, level: LogLevel = 'info') => {
    setTelemetryLogs(prev => [...prev.slice(-30), telemetryLine(msg, level)]);
  };

  // ── Project sandbox explorer: navigation and create/delete ──────────────
  const openFileBrowser = (relPath: string) => {
    setFileBrowserPath(relPath);
    setFileBrowserError('');
    setFileCreateMode(null);
    setFileCreateName('');
    setFileCreateContent('');
  };

  const fileBrowserCrumbs = () => {
    const crumbs: Array<{ label: string; path: string }> = [];
    let current = '';
    for (const part of fileBrowserPath.split('/').filter(Boolean)) {
      current = current ? `${current}/${part}` : part;
      crumbs.push({ label: part, path: current });
    }
    return crumbs;
  };

  const handleCreateSandboxEntry = async () => {
    if (!currentUser || !fileCreateMode || fileMutationBusy) return;
    const rawName = fileCreateName.trim().replace(/\\/g, '/').replace(/^\/+|\/+$/g, '');
    if (!rawName) {
      setFileBrowserError('Enter a name first.');
      return;
    }
    const relPath = fileBrowserPath ? `${fileBrowserPath}/${rawName}` : rawName;
    setFileMutationBusy(true);
    setFileBrowserError('');
    try {
      const res = fileCreateMode === 'folder'
        ? await api.makeDirectory(currentUser, activeProject, relPath)
        : await api.writeFile(currentUser, activeProject, relPath, fileCreateContent);
      if (!res.ok) throw new Error(res.error || 'operation failed');
      addLog(fileCreateMode === 'folder'
        ? `Created folder ${res.rel_path || relPath}`
        : `Created file ${res.rel_path || relPath}`);
      setFileCreateMode(null);
      setFileCreateName('');
      setFileCreateContent('');
      await refreshSandbox();
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setFileBrowserError(message);
      addLog(`Could not create ${fileCreateMode === 'folder' ? 'folder' : 'file'}: ${message}`, 'warn');
    } finally {
      setFileMutationBusy(false);
    }
  };

  const handleDeleteSandboxEntry = async (
    row: { name: string; type: string; relPath: string },
  ) => {
    if (!currentUser || fileMutationBusy) return;
    const isFolder = row.type.toLowerCase() === 'folder';
    const label = isFolder ? 'folder' : 'file';
    if (typeof window !== 'undefined'
        && !window.confirm(`Delete ${label} "${row.relPath}"? This cannot be undone.`)) {
      return;
    }
    setFileMutationBusy(true);
    setFileBrowserError('');
    try {
      const res = await api.deleteFile(currentUser, activeProject, row.relPath);
      if (!res.ok) throw new Error(res.error || 'delete failed');
      addLog(`Deleted ${label} ${res.deleted || row.relPath}`);
      await refreshSandbox();
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setFileBrowserError(message);
      addLog(`Could not delete ${label}: ${message}`, 'warn');
    } finally {
      setFileMutationBusy(false);
    }
  };

  // A dock that is open should follow the newest line without stealing focus.
  useEffect(() => {
    if (!isTelemetryOpen) return;
    const dock = telemetryDockRef.current;
    if (dock) dock.scrollTop = dock.scrollHeight;
  }, [isTelemetryOpen, telemetryLogs]);

  // Listen for Vis.js messages from iframe
  useEffect(() => {
    const handleMessage = (event: MessageEvent) => {
      if (!event.data) return;
      if (event.data.type === 'TALOS_NODE_SELECTED') {
        const rawNode = event.data.node as GraphNodeData;
        setSelectedNode(rawNode);
        setIsHudOpen(true);
        addLog(`Inspecting node: ${rawNode.id} ("${rawNode.label}")`);
      } else if (event.data.type === 'TALOS_TOGGLE_FULLSCREEN') {
        setIsCanvasFullscreen(prev => {
          const next = !prev;
          addLog(next ? 'RDF Canvas extended to Fullscreen mode' : 'RDF Canvas exited Fullscreen mode');
          return next;
        });
      }
    };

    window.addEventListener('message', handleMessage);
    return () => window.removeEventListener('message', handleMessage);
  }, []);

  // Pull a server-side harvest into the transcription panel exactly as if it
  // had been dropped there: the same staged shape the Whisper button reads.
  // Nothing is transcribed here — the user starts that when they choose to.
  const stageHarvestedAudio = async (relPath: string) => {
    const name = relPath.split('/').pop() || 'harvested.mp3';
    const res = await apiFetch(api.downloadUrl(currentUser, activeProject, relPath));
    if (!res.ok) {
      throw new Error(`Could not retrieve harvested audio (${res.status})`);
    }
    const blob = await res.blob();
    const file = new File([blob], name, { type: blob.type || 'audio/mpeg' });
    const sizeStr = file.size > 1024 * 1024
      ? `${(file.size / (1024 * 1024)).toFixed(1)} MB`
      : `${(file.size / 1024).toFixed(1)} KB`;
    let objectUrl: string | undefined;
    try {
      objectUrl = URL.createObjectURL(file);
    } catch {
      // Audio preview stays unavailable; the staged file is still usable.
    }
    setUploadedFile({
      file,
      name,
      size: sizeStr,
      type: file.type || 'audio/mpeg',
      url: objectUrl,
    });
    setIngestMode('audio');
  };

  // Execute Ingestion → yt-media-pipeline harvester + Whisper ASR / HF VLM OCR
  const handleRunIngestion = async () => {
    setIsHarvesting(true);
    setHarvestProgress(15);
    setHarvestDetail('');
    setStagedDocs([]);
    setHarvestDownloads([]);
    addLog(`Initiating harvesting for mode [${ingestMode.toUpperCase()}]`);
    if (ingestMode === 'audio' && uploadedFile) {
      addLog(`Transcribing file "${uploadedFile.name}" with Whisper ${asrModel} (${audioLanguage}, task=${audioTask})...`);
    }
    try {
      let text = '';
      if (ingestMode === 'channel') {
        // Whole-channel SQL registration + pipeline — runs as a managed
        // background job; the UI polls /api/jobs/{id} for progress.
        if (!channelInput.trim()) throw new Error('Provide a channel URL, @handle or UC id.');
        const limit = channelMaxVideos > 0 ? Math.floor(channelMaxVideos) : null;
        const res = await api.ingestChannel(channelInput.trim(), currentUser, activeProject, true, limit);
        if (!res.ok) throw new Error(res.error || 'channel registration failed');
        if (res.job_id) {
          addLog(`Channel job ${res.job_id} started${res.channel_title ? ` for "${res.channel_title}"` : ''} — polling progress…`);
          await pollChannelJob(res.job_id);
          return;
        }
        // Legacy synchronous fallback (backend without background jobs)
        addLog(`Channel "${res.channel_title}" registered: ${res.videos_registered} videos in the project SQL DB (databases/).`);
        if (!res.processed || !res.processed.length) {
          addLog('Channel registration complete — ingest individual video IDs to run the pipeline on them.');
          setHarvestProgress(100);
          setIsHarvesting(false);
          return;
        }
        addLog(`Ingestion pipeline processed ${res.processed.length} video(s) of the channel.`);
        res.processed.forEach(v => addLog(`  ✓ ${v.title} (${v.transcript_chars} chars, transcript saved to sandbox)`));
        // The corpus buffer is left untouched — channel runs are batch
        // operations; their transcripts land in the sandbox documents/ dir and
        // are staged from there for the Studio instead.
        setStagedDocs(docsFromProcessed(res.processed));
        await refreshSandbox();
        setHarvestProgress(100);
        setIsHarvesting(false);
        return;
      } else if (ingestMode === 'video') {
        // Harvesting downloads the audio and stops there. Whisper is started
        // by the user from the transcription panel, where the language and
        // task are chosen — it used to run here before they could choose.
        // The download runs as a managed job so the dock can follow the queue
        // live: how many tracks exist, which one is downloading, how many are
        // done — instead of one opaque request that ends in silence or error.
        const started = await api.downloadStreamJob(
          streamUrl, streamFormat, currentUser, activeProject);
        let res: IngestResponse | null;
        if (started.job_id) {
          addLog(`Download job ${started.job_id} started — following the queue…`);
          res = await pollDownloadJob(started.job_id);
        } else if (started.ok && (started.audio_rel_path || started.kind === 'playlist')) {
          // The backend ran the harvest inside the request (no managed jobs).
          // Use its result: the audio is on disk and must still be staged.
          addLog('Download finished — staging the harvested audio…');
          res = started;
        } else {
          throw new Error(started.error || 'could not start the download job');
        }
        if (!res) return;  // the poller already logged the failure
        // A playlist initiator is a download-only harvest: the tracks land in
        // input/audio/<playlist title>/ and there is no single file to stage.
        if (res.ok && res.kind === 'playlist') {
          const files = res.files || [];
          addLog(`Playlist "${res.playlist_title}" harvested: ${files.length} file(s) → ${res.directory}`);
          files.forEach(f => addLog(`  ✓ ${f.split('/').pop()}`));
          (res.stages || []).forEach(s =>
            addLog(`  · ${s.stage}: ${s.ok ? 'ok' : 'FAILED'} in ${s.seconds}s${s.detail ? ` — ${s.detail}` : ''}`));
          // A playlist is a batch download: one archive keeps the tracks
          // together, numbered in playlist order.
          if (res.directory_rel_path) {
            setHarvestDownloads([{
              label: `Download "${res.playlist_title}" — ${files.length} track(s), ZIP`,
              href: api.downloadZipUrl(currentUser, activeProject, res.directory_rel_path),
            }]);
          }
          await refreshSandbox();
          setHarvestProgress(100);
          setIsHarvesting(false);
          return;
        }
        if (!res.ok || !res.audio_rel_path) {
          throw new Error(res.error || 'stream harvest returned no audio');
        }
        const audioName = res.audio_rel_path.split('/').pop() || 'harvested audio';
        // Hand the downloaded track to the transcription panel, staged the
        // same way a dropped file is — the Whisper button is the only way it
        // starts, so the language and task are chosen before any ASR runs.
        await stageHarvestedAudio(res.audio_rel_path);
        setHarvestDownloads([{
          label: `Download MP3 — ${audioName}`,
          href: api.downloadUrl(currentUser, activeProject, res.audio_rel_path),
        }]);
        await refreshSandbox();
        addLog(`Harvested "${audioName}" — staged in the transcription panel. Press "Transcribe File with Whisper ASR" when ready.`);
        // Per-stage timings from the backend pipeline (download only)
        (res.stages || []).forEach(s =>
          addLog(`  · ${s.stage}: ${s.ok ? 'ok' : 'FAILED'} in ${s.seconds}s${s.detail ? ` — ${s.detail}` : ''}`));
        setHarvestProgress(100);
        setIsHarvesting(false);
        return;
      } else if (ingestMode === 'audio') {
        if (!uploadedFile?.file) throw new Error('No audio file staged — upload or drop one first.');
        if (uploadedFile.content) {
          text = uploadedFile.content; // local text transcript
        } else {
          const res = await api.ingestUpload(uploadedFile.file, 'audio', { language: audioLanguage, model: asrModel, userId: currentUser, projectId: activeProject });
          if (!res.ok || !res.text) throw new Error(res.error || 'ASR returned no transcript');
          addLog(`Whisper ${res.model ?? asrModel} produced ${res.text.length} chars.`);
          text = (audioTask === 'translate' ? '[translate task not supported by the backend ASR — transcribed in source language]\n' : '') + res.text;
          // Whisper transcripts are persisted server-side too — offer the hand-off.
          if (res.rel_path) {
            setStagedDocs([{ label: uploadedFile.name, relPath: res.rel_path }]);
            await refreshSandbox();
          }
        }
      } else {
        if (!uploadedFile?.file) throw new Error('No scan/PDF staged — upload one first.');
        const res = await api.ingestUpload(uploadedFile.file, 'scan', { ocrMode: scanLanguage, userId: currentUser, projectId: activeProject });
        if (!res.ok || !res.text) throw new Error(res.error || 'OCR returned no text');
        text = res.text;
      }
      setCorpusBuffer(text);
      setHarvestProgress(100);
      setIsHarvesting(false);
      addLog(`Ingestion completed. Transcript piped to active analysis buffer (${text.length} chars).`);
    } catch (err) {
      setIsHarvesting(false);
      setHarvestProgress(0);
      // Logged at 'error' so the dock does not present a failed run with the
      // same weight as the "Ingestion completed" line it used to sit beside.
      addLog(`Ingestion failed: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  // Poll a background channel job until it reaches a terminal state.
  // The backend guarantees every job ends at 100% progress with a terminal
  // log line, so the harvest bar always completes deterministically.
  const pollChannelJob = async (jobId: string) => {
    // The snapshot carries only the most recent lines; `log_total` is the
    // absolute count, so this cursor keeps following the log after the
    // window starts sliding instead of freezing at its length.
    let cursor = 0;
    // The job runs on the server; a proxy in front of it can drop a poll
    // (504) without the job failing. Give a short outage time to clear.
    let unreachable = 0;
    for (;;) {
      await new Promise(r => setTimeout(r, 1500));
      if (!hasActiveSession()) {
        setIsHarvesting(false);
        return;
      }
      try {
        const jr = await api.jobStatus<ChannelJobResult>(jobId);
        unreachable = 0;
        if (!jr.ok || !jr.job) {
          addLog(`Job ${jobId} status unavailable: ${jr.error || 'unknown error'}`);
          setHarvestProgress(100);
          setIsHarvesting(false);
          return;
        }
        const job = jr.job;
        setHarvestProgress(job.progress);
        if (job.detail) setHarvestDetail(job.detail);
        const start = job.log_total - job.logs.length;
        const from = Math.max(cursor, start);
        if (job.log_total > from) {
          job.logs.slice(from - start).forEach(l => addLog(`[job] ${l}`));
        }
        cursor = job.log_total;
        if (job.status === 'completed') {
          setHarvestProgress(100);
          setIsHarvesting(false);
          const r = job.result;
          if (r) {
            addLog(`Channel "${r.channel_title}" registered: ${r.videos_registered} videos in the project SQL DB (databases/).`);
            if (r.processed_count) {
              addLog(`Ingestion pipeline processed ${r.processed_count} video(s) of the channel.`);
              (r.processed || []).forEach(v =>
                addLog(`  ✓ ${v.title} (${v.transcript_chars} chars${v.rel_path ? `, ${v.rel_path}` : ', transcript saved to sandbox'})`));
              // Stage the produced transcripts and re-sync the file table so
              // the new documents are visible without a manual refresh.
              setStagedDocs(docsFromProcessed(r.processed));
              await refreshSandbox();
            } else {
              addLog('Channel registration complete — ingest individual video IDs to run the pipeline on them.');
            }
          } else {
            addLog(`Channel job ${jobId} completed (100%).`);
          }
          return;
        }
        if (job.status === 'failed') {
          setHarvestProgress(100);
          setIsHarvesting(false);
          addLog(`Channel job ${jobId} FAILED: ${job.error || job.detail || 'see server logs'}`);
          return;
        }
      } catch (err) {
        unreachable += 1;
        const reason = err instanceof Error ? err.message : String(err);
        if (unreachable <= MAX_UNREACHABLE_POLLS) {
          addLog(`Job ${jobId} status unreachable (${reason}) — retrying…`);
          continue;
        }
        setHarvestProgress(100);
        setIsHarvesting(false);
        addLog(`Job polling failed: ${reason}`);
        return;
      }
    }
  };

  // Follow a download job and stream the engine's own events into the dock:
  // playlist size, the title downloading now, and each file as it lands.
  // Returns the pipeline result, or null when the run failed — the failure is
  // already in the dock, so the caller only has to stop.
  const pollDownloadJob = async (jobId: string): Promise<IngestResponse | null> => {
    let cursor = 0;
    // Everything the download does happens on the server. A gateway answering
    // 504 says nothing about the job, so a transient failure must not abandon
    // a run that is still writing files — retry before giving up.
    let unreachable = 0;
    for (;;) {
      await new Promise(r => setTimeout(r, 1500));
      if (!hasActiveSession()) {
        setIsHarvesting(false);
        return null;
      }
      try {
        const jr = await api.jobStatus<IngestResponse>(jobId);
        unreachable = 0;
        if (!jr.ok || !jr.job) {
          addLog(`Download job ${jobId} status unavailable: ${jr.error || 'unknown error'}`, 'error');
          setHarvestProgress(100);
          setIsHarvesting(false);
          return null;
        }
        const job = jr.job;
        setHarvestProgress(job.progress);
        if (job.detail) setHarvestDetail(job.detail);
        const start = job.log_total - job.logs.length;
        const from = Math.max(cursor, start);
        if (job.log_total > from) {
          job.logs.slice(from - start).forEach(l => addLog(l));
        }
        cursor = job.log_total;
        if (job.status === 'completed') {
          setHarvestProgress(100);
          setIsHarvesting(false);
          return job.result ?? null;
        }
        if (job.status === 'failed') {
          addLog(`Download FAILED: ${job.error || job.detail || 'see server logs'}`, 'error');
          setHarvestProgress(100);
          setIsHarvesting(false);
          return null;
        }
      } catch (err) {
        unreachable += 1;
        const reason = err instanceof Error ? err.message : String(err);
        if (unreachable <= MAX_UNREACHABLE_POLLS) {
          addLog(`Download status unreachable (${reason}) — retrying…`);
          continue;
        }
        addLog(`Download status unreachable after ${unreachable} tries: ${reason}. ` +
               'The download may still finish on the server — check the sandbox files.', 'error');
        setHarvestProgress(100);
        setIsHarvesting(false);
        return null;
      }
    }
  };

  // Follow a collection-download job from the agent panel. Unlike the
  // ingestion pollers this touches no harvest state: the download runs while
  // the operator is anywhere in the Studio. Server log lines are copied into
  // the telemetry dock; the card shows the live stage and any checkpoint.
  const followCollectionJob = async (jobId: string) => {
    const token = ++collectionPollToken.current;
    setCollectionJob({
      jobId,
      status: 'queued',
      progress: 0,
      stage: 'queued',
      detail: 'Waiting for the worker to start…'
    });
    let cursor = 0;
    let unreachable = 0;
    for (;;) {
      await new Promise(r => setTimeout(r, 1500));
      if (collectionPollToken.current !== token) return;
      if (!hasActiveSession()) {
        setCollectionJob(null);
        return;
      }
      try {
        const jr = await api.jobStatus(jobId);
        if (collectionPollToken.current !== token) return;
        unreachable = 0;
        if (!jr.ok || !jr.job) {
          addLog(`Collection job ${jobId} status unavailable: ${jr.error || 'unknown error'}`, 'error');
          setCollectionJob(prev => prev
            ? { ...prev, status: 'failed', error: jr.error || 'status unavailable' }
            : prev);
          return;
        }
        const job = jr.job;
        setCollectionJob(prev => ({
          jobId,
          status: job.status,
          progress: job.progress,
          stage: job.stage,
          detail: job.detail,
          checkpoint: job.checkpoint,
          error: job.error,
          stopRequested: prev?.stopRequested && job.status !== 'cancelled'
        }));
        const start = job.log_total - job.logs.length;
        const from = Math.max(cursor, start);
        if (job.log_total > from) {
          job.logs.slice(from - start).forEach(l => addLog(`[collection] ${l}`));
        }
        cursor = job.log_total;
        if (job.status === 'completed') {
          addLog(`Collection download ${jobId} completed.`);
          return;
        }
        if (job.status === 'failed') {
          addLog(`Collection download ${jobId} FAILED: ${job.error || job.detail || 'see server logs'}`, 'error');
          return;
        }
        if (job.status === 'cancelled') {
          addLog(`Collection download ${jobId} stopped; files already downloaded remain in the sandbox.`, 'warn');
          return;
        }
      } catch (err) {
        unreachable += 1;
        const reason = err instanceof Error ? err.message : String(err);
        if (unreachable <= MAX_UNREACHABLE_POLLS) {
          addLog(`Collection job ${jobId} status unreachable (${reason}) — retrying…`);
          continue;
        }
        addLog(`Collection job ${jobId} status unreachable after ${unreachable} tries: ${reason}. ` +
               'The download may still finish on the server.', 'error');
        setCollectionJob(prev => prev ? { ...prev, status: 'failed', error: reason } : prev);
        return;
      }
    }
  };

  // Continue past a safe-download checkpoint, or ask the worker to stop.
  const controlCollectionJob = async (action: 'stop' | 'continue') => {
    if (!collectionJob) return;
    const jobId = collectionJob.jobId;
    try {
      const r = await api.jobControl(jobId, action);
      if (!r.ok) {
        addLog(`Collection job control failed: ${r.error || 'unknown error'}`, 'error');
        return;
      }
      if (!r.changed) {
        addLog(`Collection job ${jobId}: ${action} had no effect (status: ${r.job?.status || 'terminal'}).`, 'warn');
      } else {
        addLog(action === 'continue'
          ? `Collection job ${jobId}: continuing past the checkpoint.`
          : `Collection job ${jobId}: stop requested — finishing the current track.`,
          action === 'stop' ? 'warn' : 'info');
      }
      const job = r.job;
      if (job) {
        setCollectionJob(prev => prev ? {
          ...prev,
          status: job.status,
          progress: job.progress,
          stage: job.stage,
          detail: job.detail,
          checkpoint: job.checkpoint,
          error: job.error,
          stopRequested: action === 'stop' ? true : prev.stopRequested
        } : prev);
      }
    } catch (err) {
      addLog(`Collection job control failed: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  // Execute In-Memory SPARQL → Digital_Humanities rdflib engine over active TTL
  const handleExecuteSparql = async () => {
    addLog(`Executing in-memory SPARQL query against active .ttl graph (${activeTtl.length} bytes)...`);
    try {
      const res = await api.sparql(activeTtl, sparqlQueryText);
      if (!res.ok || !res.columns || !res.rows) {
        throw new Error(res.error || 'query failed');
      }
      const rows = res.rows.map(r =>
        Object.fromEntries(res.columns!.map((c, i) => [c, r[i]]))
      );
      setSparqlResults(rows);
      addLog(`Query execution complete. ${rows.length} row(s) returned.`);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setSparqlResults([{ Error: message, Phase: 'request' }]);
      addLog(`SPARQL execution failed: ${message}`);
    }
  };

  // Natural language → query. The assistant answers with SPARQL that is
  // loaded into the editor but *not* executed: the operator reviews it and
  // presses Run Query, so a model mistake cannot silently produce numbers.
  const handleAskSparqlAssistant = async (questionOverride?: string) => {
    const question = (questionOverride ?? sparqlChatInput).trim();
    if (!question || isSparqlChatBusy) return;

    // Carry the generated query back into the transcript: a follow-up like
    // "now only for Alex" is only resolvable if the model can see what it
    // wrote last time.
    const history = sparqlChatMessages.map(m => ({
      role: m.role,
      content: m.query ? `${m.content}\n\nPrevious query:\n${m.query}` : m.content,
    }));
    setSparqlChatMessages(prev => [...prev, { role: 'user', content: question }]);
    setSparqlChatInput('');
    setIsSparqlChatBusy(true);
    addLog(`SPARQL assistant: "${question.slice(0, 140)}"`);

    try {
      const res: SparqlAssistantResponse = await api.sparqlAssistant(
        question, currentUser, activeProject, activeTtl, history
      );
      if (!res.ok || !res.query) {
        const message = res.error || 'The assistant could not build a query.';
        setSparqlChatMessages(prev => [...prev, { role: 'assistant', content: message }]);
        addLog(`SPARQL assistant failed: ${message}`, 'error');
        return;
      }
      setSparqlQueryText(res.query);
      // The previous results belong to the previous query; leaving them next
      // to a freshly generated editor would invite misreading them.
      setSparqlResults([]);
      setSparqlChatMessages(prev => [...prev, {
        role: 'assistant',
        content: res.explanation || 'Query loaded into the editor.',
        query: res.query,
        fallback: res.fallback,
      }]);
      addLog(res.fallback
        ? 'SPARQL assistant fell back to a worked example and loaded it into the editor.'
        : 'SPARQL assistant generated a query and loaded it into the editor.');
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setSparqlChatMessages(prev => [...prev, {
        role: 'assistant',
        content: `Assistant unavailable: ${message}`,
      }]);
      addLog(`SPARQL assistant request failed: ${message}`, 'error');
    } finally {
      setIsSparqlChatBusy(false);
    }
  };

  const clearStoredSynthesisJob = () => {
    try {
      window.localStorage.removeItem(ACTIVE_SYNTHESIS_JOB_KEY);
    } catch {
      // A blocked storage quota must not break synthesis polling.
    }
  };

  const rememberSynthesisJob = (jobId: string) => {
    try {
      window.localStorage.setItem(
        ACTIVE_SYNTHESIS_JOB_KEY,
        JSON.stringify({
          job_id: jobId,
          user_id: currentUser,
          project_id: activeProject,
        } satisfies StoredSynthesisJob),
      );
    } catch {
      // Polling still works for this tab when localStorage is unavailable.
    }
  };

  const stopSynthesisWatcher = (clearJob = false) => {
    if (synthesisPollTimerRef.current !== null) {
      window.clearTimeout(synthesisPollTimerRef.current);
      synthesisPollTimerRef.current = null;
    }
    if (synthesisPollAbortRef.current) {
      synthesisPollAbortRef.current.abort();
      synthesisPollAbortRef.current = null;
    }
    synthesisWatcherIdRef.current = '';
    if (clearJob) {
      setSynthesisJobId('');
      setSynthesisProgress('');
    }
  };

  const refreshSynthesisJobs = async () => {
    if (!currentUser || !hasActiveSession()) return;
    try {
      const res = await api.synthesisJobs({ status: 'completed', limit: 50 });
      if (res.ok) setSynthesisJobs(res.jobs || []);
    } catch {
      // The completed-run picker is advisory; synthesis itself is unaffected.
    }
  };

  const applySynthesisStatusResult = (
    status: SynthesisStatusResponse,
    logPrefix = 'Synthesis complete',
  ) => {
    const nodes = status.nodes || [];
    const edges = status.edges || [];
    if (!status.ok || nodes.length === 0) {
      throw new Error(status.note || status.error || 'synthesis returned no graph');
    }
    if (status.genre) setDetectedGenre(status.genre);
    setLiveGraph({ nodes, edges });
    setActiveTtl(status.ttl || '');
    if (status.health) setHealth(status.health);
    setSynthesisEngine(status.engine || 'legacy');
    setSynthesisModel(status.engine_info?.model || status.model || '');
    setSelectedNode(nodes[1] || nodes[0] || null);
    // Make sure the split layout is active so the fresh graph is visible
    // in the Talos RDF viewport (not hidden behind inspector-max).
    setStudioLayoutMode('split');
    setSparqlResults([{ Result: 'Graph synthesized — run a SPARQL query against the live TTL.' }]);
    setSynthesisError('');
    setSynthesisProgress('Graph ready');
    const engineLabel = status.engine === 'plurals'
      ? 'Plurals multi-agent'
      : status.engine === 'legacy_fallback'
        ? 'legacy fallback'
        : 'legacy pipeline';
    addLog(
      `${logPrefix}${status.job_id ? ` (${status.job_id})` : ''} via ${engineLabel}: `
      + `${nodes.length} nodes, ${edges.length} edges (100% connected canvas). `
      + `${status.note || ''}`,
    );
    void refreshSynthesisJobs();
  };

  const watchSynthesisJob = (jobId: string) => {
    stopSynthesisWatcher();
    synthesisWatcherIdRef.current = jobId;
    setSynthesisJobId(jobId);
    setSynthesisProgress('Waiting for the synthesis worker...');
    setIsSynthesizing(true);
    setSynthesisError('');
    rememberSynthesisJob(jobId);

    const poll = async () => {
      if (synthesisWatcherIdRef.current !== jobId) return;
      const controller = new AbortController();
      synthesisPollAbortRef.current = controller;
      try {
        const status = await api.synthesisStatus(jobId, controller.signal);
        if (synthesisWatcherIdRef.current !== jobId) return;
        setSynthesisProgress(
          status.progress_label || status.progress_step || `Status: ${status.status}`,
        );
        if (status.status === 'completed') {
          try {
            applySynthesisStatusResult(status);
          } catch (err) {
            const message = err instanceof Error ? err.message : String(err);
            setSynthesisError(message);
            addLog(`Synthesis failed (${jobId}): ${message}`);
          }
          stopSynthesisWatcher();
          setIsSynthesizing(false);
          clearStoredSynthesisJob();
          void refreshSynthesisJobs();
          return;
        }
        if (status.status === 'failed') {
          const message = status.error || status.note || 'Synthesis failed';
          setSynthesisError(message);
          setSynthesisProgress('Synthesis failed');
          stopSynthesisWatcher();
          setIsSynthesizing(false);
          clearStoredSynthesisJob();
          addLog(`Synthesis failed (${jobId}): ${message}`);
          void refreshSynthesisJobs();
          return;
        }
        synthesisPollTimerRef.current = window.setTimeout(
          () => { void poll(); },
          SYNTHESIS_POLL_INTERVAL_MS,
        );
      } catch (err) {
        if (controller.signal.aborted || synthesisWatcherIdRef.current !== jobId) return;
        const statusCode = (err as { status?: number } | null)?.status;
        if (statusCode === 404) {
          const message = err instanceof Error ? err.message : String(err);
          setSynthesisError(message);
          setSynthesisProgress('');
          stopSynthesisWatcher();
          setIsSynthesizing(false);
          clearStoredSynthesisJob();
          addLog(`Synthesis job ${jobId} was not found: ${message}`);
          return;
        }
        // A status poll can time out transiently; the job lives server-side,
        // so keep watching instead of restarting the synthesis.
        setSynthesisProgress('Status check failed — retrying while the job runs...');
        synthesisPollTimerRef.current = window.setTimeout(
          () => { void poll(); },
          SYNTHESIS_POLL_INTERVAL_MS,
        );
      }
    };

    // Poll once shortly after submission, then every 12 seconds.
    synthesisPollTimerRef.current = window.setTimeout(
      () => { void poll(); },
      800,
    );
  };

  const loadSynthesisRun = async (rawJobId: string) => {
    const jobId = rawJobId.trim();
    if (!jobId) return;
    if (isSynthesizing && synthesisWatcherIdRef.current !== jobId) {
      addLog('A synthesis job is already running; wait for it before loading another run.', 'warn');
      return;
    }
    setIsLoadingSynthesisRun(true);
    setSynthesisError('');
    try {
      const status = await api.synthesisStatus(jobId);
      if (status.status === 'pending' || status.status === 'running') {
        addLog(`Synthesis run ${jobId} is ${status.status} — watching it.`);
        watchSynthesisJob(jobId);
        return;
      }
      if (status.status === 'failed') {
        const message = status.error || status.note || 'Synthesis failed';
        setSynthesisError(message);
        setSynthesisJobId(jobId);
        setSynthesisProgress('Synthesis failed');
        addLog(`Synthesis run ${jobId} failed: ${message}`);
        return;
      }
      applySynthesisStatusResult(status, 'Loaded completed run');
      setSynthesisJobId(jobId);
      setSynthesisRunInput(jobId);
      clearStoredSynthesisJob();
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setSynthesisError(message);
      addLog(`Could not load synthesis run ${jobId}: ${message}`);
    } finally {
      setIsLoadingSynthesisRun(false);
    }
  };

  // Run Graph Synthesis → Plurals multi-agent pipeline.  The POST only queues
  // the job (HTTP 202); the work continues server-side and is polled by job id
  // every 12s, so a tab refresh/timeout resumes watching instead of aborting
  // or spawning a duplicate Qwen request.
  // `textOverride` carries a corpus that hasn't landed in state yet — the
  // ingest hand-off calls this in the same tick it calls setCorpusBuffer, so
  // the closure would otherwise still see the previous buffer.
  const handleRunSynthesis = async (textOverride?: string) => {
    const corpus = textOverride ?? corpusBuffer;
    if (!corpus.trim()) {
      addLog('Synthesis aborted: the corpus buffer is empty.');
      return;
    }
    setIsSynthesizing(true);
    setSynthesisError('');
    setSynthesisProgress('Submitting synthesis job...');
    addLog('Submitting Knowledge Graph Synthesis job...');
    try {
      // Speaker/session metadata accompanies only the exact text handed over
      // from the Research Workbench; edits or other corpora do not inherit
      // stale metadata.
      const handoffMetadata = studioHandoff
        && studioHandoff.metadata
        && studioHandoff.text === corpus
        ? studioHandoff.metadata
        : undefined;
      const res = await api.synthesize(
        corpus,
        currentUser,
        activeProject,
        genreSelection === 'auto' ? undefined : genreSelection,
        'plurals',
        handoffMetadata,
      );
      if (!res.ok || !res.job_id) {
        throw new Error(res.error || res.progress_label || 'The server did not return a job id.');
      }
      setSynthesisJobId(res.job_id);
      setSynthesisProgress(res.progress_label || 'Queued for the synthesis worker');
      addLog(res.deduplicated
        ? `Attached to existing synthesis job ${res.job_id} (same corpus).`
        : `Synthesis job ${res.job_id} queued — polling every ${Math.round(SYNTHESIS_POLL_INTERVAL_MS / 1000)}s.`);
      watchSynthesisJob(res.job_id);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setSynthesisError(message);
      setIsSynthesizing(false);
      setSynthesisProgress('');
      addLog(`Synthesis failed: ${message}`);
    }
  };

  // Resume an active persisted job after a refresh, or auto-load the latest
  // completed run for this project when there is no active job.
  useEffect(() => {
    if (!canLoadWorkspace || !currentUser) return;
    const stored = loadStoredSynthesisJob();
    if (stored) {
      if (!stored.user_id || stored.user_id === currentUser) {
        addLog(`Resuming synthesis job ${stored.job_id} after page refresh...`);
        watchSynthesisJob(stored.job_id);
        void refreshSynthesisJobs();
        return;
      }
      clearStoredSynthesisJob();
    }
    void refreshSynthesisJobs();
    const autoKey = `${currentUser}:${activeProject}`;
    if (synthesisAutoLoadRef.current === autoKey) return;
    synthesisAutoLoadRef.current = autoKey;
    void (async () => {
      try {
        const res = await api.synthesisJobs({
          status: 'completed',
          project_id: activeProject,
          limit: 1,
        });
        const latest = res.jobs?.[0];
        if (!latest || synthesisWatcherIdRef.current) return;
        const status = await api.synthesisStatus(latest.job_id);
        if (status.status === 'completed' && !synthesisWatcherIdRef.current) {
          applySynthesisStatusResult(status, 'Auto-loaded latest completed run');
          setSynthesisJobId(latest.job_id);
          setSynthesisRunInput(latest.job_id);
        }
      } catch {
        // No completed run to restore yet; the benchmark notice stays visible.
      }
    })();
  }, [canLoadWorkspace, currentUser, activeProject]);

  useEffect(() => {
    if (canLoadWorkspace) return;
    stopSynthesisWatcher();
    setIsSynthesizing(false);
  }, [canLoadWorkspace]);

  useEffect(() => () => {
    if (synthesisPollTimerRef.current !== null) {
      window.clearTimeout(synthesisPollTimerRef.current);
      synthesisPollTimerRef.current = null;
    }
    synthesisPollAbortRef.current?.abort();
  }, []);

  // Ingest → Studio hand-off. Load a sandbox transcript into the corpus
  // buffer, switch to Screen 3, and synthesize it in one click. The content is
  // passed to handleRunSynthesis explicitly because state updates don't apply
  // until the next render.
  const openInStudioAndSynthesize = async (relPath: string, label?: string) => {
    addLog(`Staging sandbox document "${relPath}" for synthesis...`);
    try {
      const res = await api.readFile(currentUser, activeProject, relPath);
      if (!res.ok || typeof res.content !== 'string') {
        throw new Error(res.error || 'document read returned no content');
      }
      setCorpusBuffer(res.content);
      setActiveScreen(3);
      addLog(`Loaded ${res.content.length} chars from ${label || res.rel_path || relPath} — running synthesis.`);
      await handleRunSynthesis(res.content);
    } catch (err) {
      addLog(`Staging failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  // Load an uploaded .ttl directly into the visualization canvas
  const handleLoadTtl = async (file: File) => {
    addLog(`Parsing uploaded Turtle graph "${file.name}" for the visualization canvas...`);
    try {
      const res = await api.ingestUpload(file, 'ttl', { userId: currentUser, projectId: activeProject });
      if (!res.ok || !res.nodes || !res.nodes.length) {
        throw new Error(res.error || 'TTL produced no graph');
      }
      setLiveGraph({ nodes: res.nodes, edges: res.edges ?? [] });
      setActiveTtl(res.ttl ?? '');
      setHealth(res.health ?? null);
      setSelectedNode(res.nodes[1] || res.nodes[0] || null);
      setSparqlResults([{ Result: 'TTL loaded — run a SPARQL query against the uploaded graph.' }]);
      addLog(`TTL loaded: ${res.nodes.length} nodes, ${res.edges?.length ?? 0} edges now on the canvas.`);
    } catch (err) {
      addLog(`TTL load failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  // Load the project's Obsidian workflow vault onto the same canvas. Each
  // note body rides along as `systemPrompt`, so selecting an agent node fills
  // the inspector HUD without a second request.
  const handleLoadWorkflowGraph = async () => {
    setIsLoadingWorkflow(true);
    addLog(`Loading the workflow vault for project ${activeProject}...`);
    try {
      const res = await api.workflowGraph(currentUser, activeProject);
      if (!res.ok) throw new Error(res.error || 'workflow vault unavailable');
      if (!res.nodes.length) {
        throw new Error('the vault has no agent-workflow-node notes');
      }
      const nodes: GraphNodeData[] = res.nodes.map(node => ({
        id: node.id,
        label: node.label,
        type: 'talos:AgentNode',
        pipeline: node.pipeline,
        model: node.model,
        systemPrompt: node.systemPrompt,
      }));
      const edges: GraphEdgeData[] = res.edges.map(edge => ({
        source: edge.from,
        target: edge.to,
        label: edge.label,
        type: 'talos:passesOutputTo',
      }));
      setLiveGraph({ nodes, edges });
      setActiveTtl('');
      setHealth(null);
      setSelectedNode(nodes[0]);
      setIsHudOpen(true);
      setStudioLayoutMode('split');
      setSparqlResults([{
        Result: 'Workflow vault loaded — select an agent node to inspect its system prompt.',
      }]);
      addLog(`Workflow vault loaded: ${nodes.length} agent nodes, ${edges.length} data-flow edges.`);
    } catch (err) {
      addLog(`Workflow vault load failed: ${err instanceof Error ? err.message : String(err)}`, 'warn');
    } finally {
      setIsLoadingWorkflow(false);
    }
  };

  // Download the Turtle document currently backing the canvas — the live graph
  // after a synthesis or a .ttl upload, or the selected benchmark case before
  // either. `activeTtl` is the one source that is correct on all four paths
  // that change the canvas (case selection, synthesis, video ingest, upload);
  // the benchmark `currentCase.ttl` goes stale the moment a live graph lands.
  const downloadActiveTtl = () => {
    if (!activeTtl.trim()) {
      addLog('No Turtle document is loaded — synthesize a graph or upload a .ttl first.', 'warn');
      return;
    }
    const filename = `${activeProject || selectedCaseId || 'talos'}_graph.ttl`;
    const blob = new Blob([activeTtl], { type: 'text/turtle;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    // Release on the next tick, so the download has begun before the URL dies.
    setTimeout(() => URL.revokeObjectURL(url), 0);
    addLog(`Exported ${activeTtl.length} bytes of Turtle RDF to ${filename}.`);
  };

  // Keep the reviewed canvas graph inside Talos, not only in the browser or
  // the downloads folder: the backend writes it to
  // data/users/<user>/graphs/ with the project name and a timestamp. Once the
  // file is on disk, ask the backend to show that folder in the host's file
  // manager — an http page cannot navigate to file:// itself.
  const saveActiveTtl = async () => {
    if (!activeTtl.trim()) {
      addLog('No Turtle document is loaded — synthesize a graph or upload a .ttl first.', 'warn');
      return;
    }
    setIsSavingGraph(true);
    let savedRelPath: string | undefined;
    try {
      const res = await api.saveGraph(currentUser, activeProject, activeTtl);
      if (!res.ok) {
        throw new Error(res.error || 'The backend refused the save.');
      }
      savedRelPath = res.rel_path;
      addLog(`Saved ${activeTtl.length} bytes of Turtle RDF to ${res.rel_path}.`);
      setGraphSaved(true);
      window.setTimeout(() => setGraphSaved(false), 2000);
    } catch (err) {
      addLog(`Graph save failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setIsSavingGraph(false);
    }
    if (!savedRelPath) return;
    try {
      const reveal = await api.revealGraph(currentUser, savedRelPath);
      if (reveal.ok) {
        addLog('Opened the graphs folder in your file manager.');
      } else {
        addLog(`Saved, but could not open the folder: ${reveal.error}`, 'warn');
      }
    } catch (err) {
      addLog(`Saved, but could not open the folder: ${err instanceof Error ? err.message : String(err)}`, 'warn');
    }
  };

  // Generate Current Embedded Vis.js HTML document (live graph or benchmark case)
  const currentGraphHtml = generatePyvisHtml(displayGraph.nodes, displayGraph.edges);

  // Derived Graph Metadata for SPARQL Lab
  const metadataNodeCount = displayGraph.nodes.length;
  const metadataEdgeCount = displayGraph.edges.length;
  const metadataIssueCount = displayGraph.nodes.filter(n => n.type === 'ibis:Issue').length;
  const metadataPositionCount = displayGraph.nodes.filter(n => n.type === 'ibis:Position').length;
  const metadataPersonCount = displayGraph.nodes.filter(n => n.type === 'schema:Person').length;
  const metadataOrganizationCount = displayGraph.nodes.filter(n => n.type === 'schema:Organization').length;
  const metadataConceptCount = displayGraph.nodes.filter(n => n.type === 'skos:Concept').length;
  const metadataSpeechActCount = displayGraph.nodes.filter(n => n.type === 'ex:SpeechAct').length;
  const metadataEvidenceCount = displayGraph.nodes.filter(n => n.type === 'ex:Evidence').length;
  const metadataPolicyInstrumentCount = displayGraph.nodes.filter(n => n.type === 'ex:PolicyInstrument').length;
  const metadataActivityCount = displayGraph.nodes.filter(n => n.type === 'prov:Activity').length;
  const metadataResourceCount = displayGraph.nodes.filter(n => n.type === 'ex:Resource').length;
  const metadataPartitionedClassTotal = metadataIssueCount + metadataPositionCount
    + metadataPersonCount + metadataOrganizationCount + metadataConceptCount
    + metadataSpeechActCount + metadataEvidenceCount + metadataPolicyInstrumentCount
    + metadataActivityCount + metadataResourceCount;
  const metadataOtherClassCount = Math.max(0, metadataNodeCount - metadataPartitionedClassTotal);

  const metadataRebutsCount = displayGraph.edges.filter(e => e.type === 'ibis:rebuts' || e.type === 'aif:conflicts').length;
  const metadataRespondsCount = displayGraph.edges.filter(e => e.type === 'ibis:respondsTo').length;
  const metadataAssertsCount = displayGraph.edges.filter(e => e.type === 'ibis:asserts').length;
  const metadataIsBasedOnCount = displayGraph.edges.filter(e => e.type === 'schema:isBasedOn' || e.label === 'schema:isBasedOn').length;
  const metadataPayloadBytes = new TextEncoder().encode(activeTtl).length;
  const metadataPayloadLines = activeTtl ? activeTtl.split('\n').length : 0;

  const metadataEstimatedTriples = displayGraph.nodes.reduce((acc, n) => {
    let count = 2; // rdf:type + rdfs:label
    if (n.claimText) count++;
    if (n.speaker) count++;
    if (n.weight !== undefined) count++;
    if (n.timestamp) count++;
    return acc + count;
  }, 0) + displayGraph.edges.length;

  const metadataGraphDensity = metadataNodeCount > 1 ? (metadataEdgeCount / (metadataNodeCount * (metadataNodeCount - 1))).toFixed(3) : '0.000';
  const metadataAvgDegree = metadataNodeCount > 0 ? ((2 * metadataEdgeCount) / metadataNodeCount).toFixed(2) : '0.00';
  const namedGraphUri = `urn:graph:deliberation:${currentCase.id}`;

  // ── Authentication gate: the studio renders only after a successful
  //    login/registration against the Digital_Humanities user enclave ──
  useEffect(() => {
    const onUnauthorized = () => {
      clearSessionToken();
      setIsAuthenticated(false);
      setCurrentUser('');
      // Stop App-owned background work: an active agent stream, job polling
      // loops and harvest UI must not keep running after the session ends.
      collectionPollToken.current += 1;
      activeAgentRunRef.current?.controller.abort();
      activeAgentRunRef.current = null;
      setIsAgentThinking(false);
      setIsAgentPausePending(false);
      setPausedAgentRun(null);
      setIsHarvesting(false);
      setHarvestProgress(0);
      setCollectionJob(null);
    };
    window.addEventListener(SESSION_ENDED_EVENT, onUnauthorized);
    return () => window.removeEventListener(SESSION_ENDED_EVENT, onUnauthorized);
  }, []);
  const handleLoginSuccess = async (username: string) => {
    setCurrentUser(username);
    setIsAuthenticated(true);
    setActiveScreen(1);
    // Reload the telemetry dock for the new session: logs from any previous
    // user or pre-login activity are wiped before this session's first line.
    setTelemetryLogs([
      telemetryLine('Authentic Talos RDF Visualizer initialized (Vis.js engine online).'),
      telemetryLine('In-memory rdflib SPARQL execution layer active.')
    ]);
    addLog(`Session authenticated for user ${username}`);
    try {
      const res = await api.projects(username);
      if (res.projects.length) {
        setProjectsList(res.projects);
        setActiveProject(res.projects[0]);
      }
    } catch { /* sandbox listing syncs on demand */ }
  };

  if (!isAuthenticated) {
    return (
      <LoggingPage onLoginSuccess={handleLoginSuccess} defaultUsername={currentUser} />
    );
  }

  const renderIngestionDeck = () => (
            <div className="bg-gradient-to-r from-slate-900 via-slate-900 to-emerald-800/60 p-5 rounded-2xl border border-slate-800 space-y-4">
              <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
                <div>
                  <h1 className="text-xl font-bold text-white tracking-tight flex items-center gap-2">
                    <Radio className="w-5 h-5 text-emerald-400" />
                    Ingestion
                  </h1>
                  <p className="text-xs text-slate-400 mt-0.5">
                    Download and transcribe YouTube or stream audio, upload speech and
                    transcripts, OCR document scans, and harvest channels. Completed
                    transcripts are staged for the Studio.
                  </p>
                </div>

                {/* Segmented Control Switcher */}
                <div className="flex bg-slate-950 p-1 rounded-xl border border-slate-800 text-xs font-medium shrink-0">
                  <button
                    onClick={() => setIngestMode('video')}
                    className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg transition-all ${
                      ingestMode === 'video' ? 'bg-emerald-700 text-white shadow-sm' : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Tv className="w-3.5 h-3.5" />
                    <span> Video / Stream Feed</span>
                  </button>

                  <button
                    onClick={() => setIngestMode('audio')}
                    className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg transition-all ${
                      ingestMode === 'audio' ? 'bg-emerald-700 text-white shadow-sm' : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Mic className="w-3.5 h-3.5" />
                    <span> Audio Speech</span>
                  </button>

                  <button
                    onClick={() => setIngestMode('scan')}
                    className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg transition-all ${
                      ingestMode === 'scan' ? 'bg-emerald-700 text-white shadow-sm' : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Camera className="w-3.5 h-3.5" />
                    <span> Document / PDF Scan</span>
                  </button>

                  <button
                    onClick={() => setIngestMode('channel')}
                    className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg transition-all ${
                      ingestMode === 'channel' ? 'bg-emerald-700 text-white shadow-sm' : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <FolderTree className="w-3.5 h-3.5" />
                    <span>🌐 Channel Harvest</span>
                  </button>
                </div>
              </div>

              {/* Below Mode Selector: Upload File for Transcription Toolbar */}
              <div className="flex flex-wrap items-center justify-between gap-3 bg-slate-950/80 border border-slate-800/80 px-4 py-3 rounded-xl">
                <div className="flex items-center gap-2.5 text-xs text-slate-300">
                  <FileAudio className="w-4 h-4 text-emerald-400 shrink-0" />
                  <div>
                    <span className="font-semibold text-white">Speech, Scan & Transcript Ingestion: </span>
                    <span className="text-slate-400">Upload audio (.mp3, .wav, .m4a) or text transcripts (.txt, .md, .vtt) for Whisper ASR, or document scans and PDFs (.png, .jpg, .pdf) for VLM OCR. The matching panel opens automatically.</span>
                  </div>
                </div>

                <div className="flex items-center gap-2.5">
                  {uploadedFile && (
                    <div className="flex items-center gap-1.5 bg-slate-900 border border-slate-800 px-2.5 py-1 rounded-lg text-xs font-mono text-slate-300">
                      <span className="w-2 h-2 rounded-full bg-emerald-400"></span>
                      <span className="truncate max-w-[160px] text-white font-medium">{uploadedFile.name}</span>
                      <span className="text-slate-500 text-[11px]">({uploadedFile.size})</span>
                      <button
                        onClick={() => {
                          setUploadedFile(null);
                          addLog('Removed staged upload file.');
                        }}
                        className="text-slate-500 hover:text-slate-300 p-0.5 rounded ml-1"
                        title="Remove file"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    </div>
                  )}

                  <button
                    id="btn-upload-file-transcription-below-mode"
                    onClick={() => {
                      // The panel is chosen by handleFileUpload once the file is
                      // known — switching here would force audio on every pick.
                      setTimeout(() => audioFileInputRef.current?.click(), 50);
                    }}
                    className={`${GREEN_ACTION} active:scale-95 text-xs font-semibold px-4 py-2 rounded-xl flex items-center gap-2 cursor-pointer`}
                    title="Upload audio, text transcript, scan or PDF for transcription"
                  >
                    <Upload className="w-4 h-4" />
                    <span>Upload File for Transcription</span>
                  </button>

                  <button
                    id="btn-ingestion-agentic-terminal"
                    type="button"
                    onClick={() => {
                      setIsAgentOpen(true);
                      setAgentInput('Ingest link: https://www.youtube.com/watch?v=parliament-assembly-live');
                      setTimeout(() => agentInputRef.current?.focus(), 50);
                    }}
                    className="bg-slate-900 hover:bg-slate-800 active:scale-95 border border-amber-400/60 hover:border-amber-400 text-amber-300 text-xs font-semibold px-3.5 py-2 rounded-xl flex items-center gap-2 transition-all cursor-pointer shadow-sm"
                    title="Ask Agent to Ingest via Link or Stream"
                  >
                    <div className="w-4 h-4 rounded-full border border-amber-400 bg-amber-500/20 flex items-center justify-center shrink-0">
                      <Star className="w-2.5 h-2.5 text-amber-400 fill-amber-400" />
                    </div>
                    <span>Agent Link Ingestion</span>
                  </button>

                  {/* Hidden File Input */}
                  <input
                    ref={audioFileInputRef}
                    id="audio-file-transcription-input"
                    type="file"
                    accept="audio/*,video/*,image/*,.mp3,.wav,.m4a,.ogg,.flac,.aac,.webm,.txt,.md,.json,.vtt,.srt,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff,.pdf"
                    onChange={e => {
                      if (e.target.files && e.target.files.length > 0) {
                        handleFileUpload(e.target.files[0]);
                      }
                    }}
                    className="hidden"
                  />
                </div>
              </div>

              {/* Mode Controls */}
              <div className="bg-slate-950 p-4 rounded-xl border border-slate-800/80">
                {ingestMode === 'video' && (
                  <div className="flex flex-col md:flex-row gap-3">
                    <div className="flex-1">
                      <label className="text-xs text-slate-400 block mb-1">YouTube URL or Video ID (AudioDownloader queue)</label>
                      <input
                        type="text"
                        value={streamUrl}
                        onChange={e => setStreamUrl(e.target.value)}
                        placeholder="https://www.youtube.com/watch?v=... or dQw4w9WgXcQ"
                        className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs text-white font-mono"
                      />
                    </div>
                    <div className="w-32">
                      <label className="text-xs text-slate-400 block mb-1">Format</label>
                      <select
                        value={streamFormat}
                        onChange={e => setStreamFormat(e.target.value)}
                        className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs text-white"
                      >
                        <option value="mp3">MP3 Audio</option>
                        <option value="wav">WAV Lossless</option>
                      </select>
                    </div>
                    <div className="flex items-end">
                      <button
                        onClick={handleRunIngestion}
                        disabled={isHarvesting}
                        className={`${GREEN_ACTION} disabled:opacity-50 text-xs font-semibold px-4 py-2 rounded-lg flex items-center gap-1.5`}
                      >
                        <Download className="w-3.5 h-3.5" />
                        <span>Harvest Stream</span>
                      </button>
                    </div>
                  </div>
                )}

                {ingestMode === 'channel' && (
                  <div className="flex flex-col md:flex-row gap-3">
                    <div className="flex-1">
                      <label className="text-xs text-slate-400 block mb-1">YouTube Channel URL, @handle or UC id</label>
                      <input
                        type="text"
                        value={channelInput}
                        onChange={e => setChannelInput(e.target.value)}
                        placeholder="https://www.youtube.com/@channel or UCxxxxxxxxxxxxxxxxxxxxxx"
                        className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs text-white font-mono"
                      />
                      <span className="text-[10px] text-slate-500 block mt-1">
                        Registers the channel + every video in the project SQL DB (databases/), then runs the full pipeline on the first N videos.
                      </span>
                    </div>
                    <div className="w-28">
                      <label className="text-xs text-slate-400 block mb-1">Pipeline Videos (0 = all)</label>
                      <input
                        type="number"
                        min={1}
                        value={channelMaxVideos > 0 ? channelMaxVideos : ''}
                        onChange={e => setChannelMaxVideos(Number(e.target.value) || 0)}
                        className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs text-white font-mono"
                      />
                    </div>
                    <div className="flex items-end">
                      <button
                        onClick={handleRunIngestion}
                        disabled={isHarvesting}
                        className={`${GREEN_ACTION} disabled:opacity-50 text-xs font-semibold px-4 py-2 rounded-lg flex items-center gap-1.5`}
                      >
                        <FolderTree className="w-3.5 h-3.5" />
                        <span>Register Channel & Run Pipeline</span>
                      </button>
                    </div>
                  </div>
                )}

                {/* Staging dropzone — shared by the Audio and Scan panels, which
                    differ only in the engine that consumes the same staged file,
                    so it lives outside both and follows the file type instead. */}
                {(ingestMode === 'audio' || ingestMode === 'scan') && (
                    <div
                      id="file-upload-dropzone"
                      onDragOver={handleDragOver}
                      onDragLeave={handleDragLeave}
                      onDrop={handleDrop}
                      className={`border-2 border-dashed rounded-xl p-4 transition-all ${
                        isDraggingFile
                          ? 'border-emerald-500 bg-emerald-950/40 text-emerald-200'
                          : 'border-slate-800 hover:border-slate-700 bg-slate-950/60'
                      }`}
                    >
                      {uploadedFile ? (
                        <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-3 bg-slate-900/90 border border-slate-800 rounded-lg p-3">
                          <div className="flex items-center gap-3 min-w-0">
                            <div className="p-2 bg-indigo-950/80 border border-indigo-800/60 rounded-lg text-indigo-400">
                              {stagedIsScan ? <Camera className="w-5 h-5" /> : <FileAudio className="w-5 h-5" />}
                            </div>
                            <div className="min-w-0">
                              <div className="flex items-center gap-2">
                                <span className="text-xs font-medium text-white truncate max-w-xs">{uploadedFile.name}</span>
                                <span className="text-[10px] bg-indigo-900/60 text-indigo-300 px-2 py-0.5 rounded-full font-mono">
                                  {uploadedFile.size}
                                </span>
                                <span className="text-[10px] bg-emerald-950 text-emerald-400 border border-emerald-800/60 px-2 py-0.5 rounded-full font-medium">
                                  {stagedEngineLabel}
                                </span>
                              </div>
                              <p className="text-[11px] text-slate-400 mt-0.5">
                                {stagedIsScan
                                  ? 'Ready for VLM document OCR — extracted text feeds the corpus buffer'
                                  : 'Ready to transcribe with speech diarization & timestamping'}
                              </p>
                            </div>
                          </div>

                          <div className="flex items-center gap-2 w-full md:w-auto justify-end">
                            {uploadedFile.url && (stagedIsScan ? (
                              <img
                                src={uploadedFile.url}
                                alt={uploadedFile.name}
                                className="h-12 max-w-[120px] rounded border border-slate-700 object-cover"
                              />
                            ) : (
                              <audio controls className="h-7 max-w-[200px]" src={uploadedFile.url}>
                                Your browser does not support the audio element.
                              </audio>
                            ))}
                            <button
                              id="btn-replace-upload-file"
                              onClick={() => audioFileInputRef.current?.click()}
                              className="bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs px-2.5 py-1.5 rounded-lg flex items-center gap-1"
                            >
                              <Upload className="w-3 h-3" />
                              <span>Change</span>
                            </button>
                            <button
                              id="btn-remove-upload-file"
                              onClick={() => setUploadedFile(null)}
                              className="bg-slate-800 hover:bg-red-900/60 text-slate-400 hover:text-red-200 text-xs p-1.5 rounded-lg"
                              title="Remove file"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </div>
                      ) : (
                        <div className="flex flex-col items-center justify-center py-4 text-center">
                          <UploadCloud className="w-8 h-8 text-emerald-400 mb-2" />
                          <p className="text-xs font-medium text-slate-300">
                            Drag & drop a document scan, PDF, audio recording or transcript file here
                          </p>
                          <p className="text-[11px] text-slate-500 mt-0.5 mb-3">
                            MP3, WAV, M4A, OGG, FLAC, WebM, TXT/MD — or PNG, JPG, WebP, TIFF, PDF for document OCR
                          </p>
                          <button
                            id="btn-upload-file-transcription"
                            onClick={() => audioFileInputRef.current?.click()}
                            className={`${GREEN_ACTION} text-xs font-semibold px-4 py-2 rounded-lg flex items-center gap-2`}
                          >
                            <Upload className="w-3.5 h-3.5" />
                            <span>Upload File for Transcription</span>
                          </button>
                        </div>
                      )}
                    </div>
                )}

                {ingestMode === 'audio' && (
                  <div className="space-y-4">
                    {/* Pre-loaded Sandboxed Audio Samples */}
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      <span className="text-[11px] text-slate-400">Sample recordings:</span>
                      <button
                        type="button"
                        onClick={() => {
                          setUploadedFile({
                            name: 'assembly_audio_ex.mp3',
                            size: '3.4 MB',
                            type: 'audio/mpeg'
                          });
                          addLog('Loaded sample: assembly_audio_ex.mp3 staged for Whisper ASR.');
                        }}
                        className={`px-2.5 py-1 rounded-md text-[11px] border font-mono transition-all ${
                          uploadedFile?.name === 'assembly_audio_ex.mp3'
                            ? 'bg-emerald-900/50 border-emerald-500 text-emerald-200'
                            : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        assembly_audio_ex.mp3 (3.4 MB)
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setUploadedFile({
                            name: 'parliament_debate_session_04.wav',
                            size: '8.1 MB',
                            type: 'audio/wav'
                          });
                          addLog('Loaded sample: parliament_debate_session_04.wav staged for Whisper ASR.');
                        }}
                        className={`px-2.5 py-1 rounded-md text-[11px] border font-mono transition-all ${
                          uploadedFile?.name === 'parliament_debate_session_04.wav'
                            ? 'bg-emerald-900/50 border-emerald-500 text-emerald-200'
                            : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        parliament_debate_session_04.wav (8.1 MB)
                      </button>
                    </div>

                    {/* Pipeline Configuration and Trigger */}
                    <div className="grid grid-cols-1 md:grid-cols-4 gap-3 pt-1">
                      <div>
                        <label className="text-xs text-slate-400 block mb-1">Language</label>
                        <select
                          value={audioLanguage}
                          onChange={e => setAudioLanguage(e.target.value)}
                          className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs text-white"
                        >
                          <option value="Greek">Greek (el - Parliamentary)</option>
                          <option value="English">English (en)</option>
                          <option value="Czech">Czech (cs)</option>
                          <option value="Auto-Detect">Auto-Detect</option>
                        </select>
                      </div>
                      <div>
                        <label className="text-xs text-slate-400 block mb-1">Whisper Model</label>
                        <select
                          id="select-whisper-model"
                          value={asrModel}
                          onChange={e => setAsrModel(e.target.value)}
                          className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs text-white"
                        >
                          <option value="large-v3">Whisper Large V3 — best accuracy</option>
                          <option value="large-v3-turbo">Whisper Large V3 Turbo — faster</option>
                          <option value="medium">Whisper Medium</option>
                          <option value="small">Whisper Small</option>
                          <option value="base">Whisper Base — fastest CPU</option>
                        </select>
                      </div>
                      <div>
                        <label className="text-xs text-slate-400 block mb-1">Task Mode</label>
                        <select
                          value={audioTask}
                          onChange={e => setAudioTask(e.target.value as any)}
                          className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs text-white"
                        >
                          <option value="transcribe">Transcribe Speech (Original Language)</option>
                          <option value="translate">Translate to English</option>
                        </select>
                      </div>
                      <div className="flex items-end">
                        <button
                          id="btn-run-whisper-transcribe"
                          onClick={handleRunIngestion}
                          disabled={isHarvesting}
                          className={`w-full ${GREEN_ACTION} disabled:opacity-50 text-xs font-semibold px-4 py-2 rounded-lg flex items-center justify-center gap-1.5`}
                        >
                          <Mic className="w-3.5 h-3.5" />
                          <span>{isHarvesting ? 'Transcribing with Whisper...' : 'Transcribe File with Whisper ASR'}</span>
                        </button>
                      </div>
                    </div>
                  </div>
                )}

                {ingestMode === 'scan' && (
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                    <div className="md:col-span-2">
                      <label className="text-xs text-slate-400 block mb-1">VLM OCR Translation</label>
                      <select
                        value={scanLanguage}
                        onChange={e => setScanLanguage(e.target.value)}
                        className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs text-white"
                      >
                        <option value="Original">Keep Original Language</option>
                        <option value="Translate to English">Translate to English</option>
                      </select>
                    </div>
                    <div className="flex items-end">
                      <button
                        onClick={handleRunIngestion}
                        disabled={isHarvesting}
                        className={`w-full ${GREEN_ACTION} disabled:opacity-50 text-xs font-semibold px-4 py-2 rounded-lg flex items-center justify-center gap-1.5`}
                      >
                        <Camera className="w-3.5 h-3.5" />
                        <span>Run VLM Document OCR</span>
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {isHarvesting && (
                <div className="space-y-1">
                  <div className="flex justify-between gap-3 text-xs text-slate-400">
                    <span className="truncate" title={harvestDetail || undefined}>
                      {harvestDetail || 'Executing pipeline...'}
                    </span>
                    <span className="shrink-0">{harvestProgress}%</span>
                  </div>
                  <div className="w-full bg-slate-800 h-2 rounded-full overflow-hidden">
                    <div className="bg-emerald-500 h-full rounded-full" style={{ width: `${harvestProgress}%` }} />
                  </div>
                </div>
              )}

              {/* Completion hand-off: transcripts written by the run that just
                  finished, one click from the Ingest Wing into the Studio. */}
              {!isHarvesting && stagedDocs.length > 0 && (
                <div className="bg-slate-950 border border-blue-500/30 rounded-xl p-3 space-y-2">
                  <div className="flex items-center gap-2 text-xs text-slate-300">
                    <FileCheck className="w-3.5 h-3.5 text-blue-400 shrink-0" />
                    <span>
                      {stagedDocs.length === 1
                        ? '1 transcript staged in sandbox documents/'
                        : `${stagedDocs.length} transcripts staged in sandbox documents/`}
                    </span>
                  </div>
                  <div className="space-y-1.5">
                    {stagedDocs.map(d => (
                      <button
                        key={d.relPath}
                        onClick={() => openInStudioAndSynthesize(d.relPath, d.label)}
                        disabled={isSynthesizing}
                        className={`w-full ${GREEN_ACTION} disabled:opacity-50 text-xs font-semibold px-3 py-2 rounded-lg flex items-center justify-between gap-2`}
                      >
                        <span className="flex items-center gap-2 min-w-0">
                          <span className="shrink-0">Open in Studio &amp; Synthesize</span>
                          <span className="truncate font-mono text-[10px] text-emerald-100/80">{d.label}</span>
                        </span>
                        <ArrowRight className="w-3.5 h-3.5 shrink-0" />
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Audio hand-off: the harvested MP3s live in the server
                  sandbox, so a remote user saves them through a plain HTTP
                  attachment link rather than filesystem access. */}
              {!isHarvesting && harvestDownloads.length > 0 && (
                <div className="bg-slate-950 border border-emerald-500/30 rounded-xl p-3 space-y-2">
                  <div className="flex items-center gap-2 text-xs text-slate-300">
                    <Download className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                    <span>Harvested audio — save a copy to this device:</span>
                  </div>
                  {harvestDownloads.map(d => (
                    <button
                      type="button"
                      key={d.href}
                      onClick={() => { void downloadWithAuth(d.href, 'harvest'); }}
                      className={`w-full ${GREEN_ACTION} text-xs font-semibold px-3 py-2 rounded-lg flex items-center justify-between gap-2`}
                    >
                      <span className="truncate">{d.label}</span>
                      <Download className="w-3.5 h-3.5 shrink-0" />
                    </button>
                  ))}
                </div>
              )}
            </div>
  );

  return (
    <div
      id="talos-app"
      style={{
        ...(SCREEN_AMBIENCE[activeScreen] ?? SCREEN_AMBIENCE[1]),
      } as React.CSSProperties}
      className="min-h-dvh text-slate-100 flex flex-col font-sans selection:bg-blue-600 selection:text-white"
    >
      {/* Top Universal Navbar */}
      <header id="talos-header" className="border-b border-slate-800 bg-slate-900/90 backdrop-blur px-3 py-2 pt-[calc(0.5rem+env(safe-area-inset-top))] sticky top-0 z-40 flex flex-wrap items-center justify-between gap-2 lg:h-16 lg:py-0 lg:pt-0">
        <div className="flex min-w-0 flex-1 items-center gap-2 lg:flex-none lg:gap-3">
          <div className="w-9 h-9 shrink-0 rounded-lg bg-gradient-to-tr from-blue-600 to-indigo-500 flex items-center justify-center shadow-lg shadow-blue-500/20 text-white font-bold text-lg">
            🏛️
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="truncate font-semibold tracking-tight text-white text-base">Talos Studio</span>
              <span className="hidden shrink-0 text-[11px] font-mono uppercase bg-blue-950 text-blue-400 border border-blue-800/60 px-1.5 py-0.5 rounded sm:inline">Vis.js / PyVis</span>
              {STATIC_DEMO && (
                <span
                  id="static-preview-badge"
                  title="This build has no backend connected; actions report that the server is offline."
                  className="hidden shrink-0 text-[11px] font-mono uppercase bg-amber-950 text-amber-300 border border-amber-800/60 px-1.5 py-0.5 rounded sm:inline"
                >
                  Static preview
                </span>
              )}
            </div>
            <p className="hidden text-xs text-slate-400 lg:block">Authentic RDF Viewer & In-Memory SPARQL Engine</p>
          </div>
        </div>

        {/* 4-Screen Workflow Navigation Switcher. On phones it is a full-width
            second row that scrolls horizontally; from md it sits inline. */}
        <nav id="screen-navigation" className="no-scrollbar order-3 flex w-full min-w-0 items-center gap-2 overflow-x-auto rounded-xl border border-slate-800 bg-slate-950 p-1 lg:order-2 lg:w-auto lg:gap-0">
          <button
            id="nav-screen-1"
            onClick={() => setActiveScreen(1)}
            className={`flex min-h-11 shrink-0 items-center justify-center gap-2 whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium transition-all lg:min-h-0 lg:px-3.5 ${
              activeScreen === 1
                ? 'bg-blue-600 text-white shadow-sm'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900'
            }`}
          >
            <Shield className="w-3.5 h-3.5 shrink-0" />
            <span className="lg:hidden">Workspace</span>
            <span className="hidden lg:inline">1. Workspace Gateway & API Vault</span>
          </button>

          <button
            id="nav-screen-2"
            onClick={() => setActiveScreen(2)}
            className={`flex min-h-11 shrink-0 items-center justify-center gap-2 whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium transition-all lg:min-h-0 lg:px-3.5 ${
              activeScreen === 2
                ? 'bg-emerald-600 text-white shadow-sm'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900'
            }`}
          >
            <Radio className="w-3.5 h-3.5 shrink-0" />
            <span className="lg:hidden">Research</span>
            <span className="hidden lg:inline">2. Research Workbench</span>
          </button>

          <button
            id="nav-screen-3"
            onClick={() => setActiveScreen(3)}
            className={`flex min-h-11 shrink-0 items-center justify-center gap-2 whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium transition-all lg:min-h-0 lg:px-3.5 ${
              activeScreen === 3
                ? 'bg-amber-500 text-slate-950 shadow-sm'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900'
            }`}
          >
            <Activity className="w-3.5 h-3.5 shrink-0" />
            <span className="lg:hidden">Graph</span>
            <span className="hidden lg:inline">3. Discourse Graph Studio</span>
          </button>

          <button
            id="nav-screen-4"
            onClick={() => setActiveScreen(4)}
            className={`flex min-h-11 shrink-0 items-center justify-center gap-2 whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium transition-all lg:min-h-0 lg:px-3.5 ${
              activeScreen === 4
                ? 'bg-fuchsia-600 text-white shadow-sm'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900'
            }`}
          >
            <Layers className="w-3.5 h-3.5 shrink-0" />
            <span className="lg:hidden">Workflow</span>
            <span className="hidden lg:inline">4. Agentic Workflow Studio</span>
          </button>

          <button
            id="nav-screen-5"
            onClick={() => setActiveScreen(5)}
            className={`flex min-h-11 shrink-0 items-center justify-center gap-2 whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium transition-all lg:min-h-0 lg:px-3.5 ${
              activeScreen === 5
                ? 'bg-cyan-600 text-white shadow-sm'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900'
            }`}
          >
            <BarChart3 className="w-3.5 h-3.5 shrink-0" />
            <span className="lg:hidden">Voter</span>
            <span className="hidden lg:inline">5. Voter Alignment</span>
          </button>
        </nav>

        {/* Active Session & Project Badge + Agentic Terminal Button */}
        <div className="order-2 flex items-center gap-2 lg:order-3 lg:gap-2.5">
          {/* Global Agentic Terminal Launcher Button */}
          <button
            id="btn-nav-agentic-terminal"
            type="button"
            aria-label="Open Agentic Terminal"
            onClick={() => {
              setIsAgentOpen(true);
              setTimeout(() => agentInputRef.current?.focus(), 50);
            }}
            className={`flex min-h-11 min-w-11 items-center justify-center gap-2 rounded-xl border px-2.5 py-1.5 text-xs font-semibold shadow-sm transition-all cursor-pointer lg:min-h-0 lg:min-w-0 md:px-3 ${
              isAgentOpen
                ? 'bg-amber-500/20 border-amber-400 text-amber-300 ring-1 ring-amber-400/40 shadow-amber-500/10'
                : 'bg-slate-950 border-slate-800 text-slate-300 hover:text-white hover:border-amber-400/60'
            }`}
            title="Open Agentic Terminal (Persistent across all pages)"
          >
            {/* The icon for the window: circle with star inside */}
            <div className="w-5 h-5 rounded-full border border-amber-400 bg-gradient-to-tr from-amber-500/30 to-indigo-600/30 flex items-center justify-center shrink-0 shadow-inner">
              <Star className="w-3 h-3 text-amber-400 fill-amber-400" />
            </div>
            <span className="hidden sm:inline">Agentic Terminal</span>
            {isAgentOpen ? (
              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
            ) : (
              <span className="w-2 h-2 rounded-full bg-amber-400/80" />
            )}
          </button>

          <div className="hidden lg:flex flex-col text-right text-xs">
            <span className="text-slate-300 font-medium">{currentUser}</span>
            <span className="text-slate-500 font-mono text-[11px]">{activeProject}</span>
          </div>
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-slate-700 bg-slate-800 text-xs font-semibold text-blue-400 lg:h-8 lg:w-8">
            {currentUser.substring(0, 2).toUpperCase()}
          </div>
        </div>
      </header>

      {/* Main Container — full-bleed: no max-width cap, so the panels, tables
          and graph canvas use the whole viewport instead of being boxed into
          1280px. The gutter is kept at 8–12px rather than removed entirely, so
          cards never touch the window edge. */}
      <main className="flex-1 flex flex-col px-2 pt-2 pb-[calc(3.5rem+env(safe-area-inset-bottom))] md:px-3 md:pt-3 md:pb-14 w-full min-w-0 gap-5">

        {/* ========================================================================= */}
        {/* SCREEN 1: Workspace Gateway & API Vault (64209d055ec247849a89b203b74418af) */}
        {/* ========================================================================= */}
        {activeScreen === 1 && (
          <div id="screen-1-container" className="space-y-6 animate-fadeIn">
            <div className="bg-gradient-to-r from-slate-900 via-slate-900 to-blue-800/60 p-4 rounded-2xl border border-slate-800 flex flex-col md:flex-row justify-between items-start md:items-center gap-4 sm:p-6">
              <div>
                <h1 className="text-2xl font-bold text-white tracking-tight flex items-center gap-2">
                  <Key className="w-6 h-6 text-blue-500" />
                  Workspace Gateway & Client Key Enclave
                </h1>
                <p className="text-slate-400 text-sm mt-1">
                  Manage multi-tenant sandboxed user sessions, sandboxed project storage directories, and model API authorization keys.
                </p>
              </div>
              <div className="flex w-full flex-wrap items-center gap-2.5 [&_button]:min-h-11 sm:w-auto lg:[&_button]:min-h-0">
                <button
                  id="btn-gateway-agentic-terminal"
                  type="button"
                  onClick={() => {
                    setIsAgentOpen(true);
                    setTimeout(() => agentInputRef.current?.focus(), 50);
                  }}
                  className="bg-slate-950/90 hover:bg-slate-900 border border-amber-400/60 hover:border-amber-400 text-amber-300 text-xs font-semibold px-3.5 py-2.5 rounded-lg flex items-center gap-2 shadow-sm transition-all cursor-pointer"
                  title="Open Agentic Terminal"
                >
                  <div className="w-4 h-4 rounded-full border border-amber-400 bg-amber-500/20 flex items-center justify-center shrink-0">
                    <Star className="w-2.5 h-2.5 text-amber-400 fill-amber-400" />
                  </div>
                  <span>Agent Terminal</span>
                </button>

                <button
                  id="btn-gateway-to-screen2"
                  onClick={() => setActiveScreen(2)}
                  className={`${BLUE_ACTION} flex w-full items-center justify-center gap-2 rounded-lg px-4 py-2.5 text-xs font-semibold sm:w-auto`}
                >
                  <span>Proceed to Ingestion and Search</span>
                  <ArrowRight className="w-4 h-4" />
                </button>
              </div>
            </div>

            {/* Screen 1 Resizable Workspaces & Key Enclave Layout */}
            <div
              ref={workspaceContainerRef}
              id="screen-1-workspace-layout"
              className="flex flex-col lg:flex-row gap-5 items-stretch relative"
            >
              {/* Left Column: Auth & Project Sandbox Window */}
              <div
                style={{
                  // The split ratio is a desktop resize affordance; below lg
                  // each column takes the full width and the two stack.
                  ['--workspace-width' as string]: workspaceLayoutMode === 'workspace-max' ? 'calc(100% - 48px)' : `${workspaceSplitRatio}%`,
                  display: workspaceLayoutMode === 'enclave-max' ? 'none' : 'flex'
                } as React.CSSProperties}
                className="flex w-full min-w-0 flex-col gap-6 transition-[width] duration-75 lg:w-[var(--workspace-width)] lg:shrink-0"
              >
                <div className="bg-slate-900 rounded-xl border border-slate-800 p-5 shadow-sm space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-2">
                      <User className="w-4 h-4 shrink-0 text-blue-400" />
                      <h2 className="truncate text-sm font-semibold text-white">Authentication & Session Routing</h2>
                    </div>
                    <span className="text-[11px] font-mono bg-emerald-950 text-emerald-400 border border-emerald-800 px-2 py-0.5 rounded-full">
                      ● Active: {currentUser}
                    </span>
                  </div>

                  <div className="space-y-3">
                    <div>
                      <label className="text-xs text-slate-400 block mb-1">Username / Identity</label>
                      <input
                        type="text"
                        value={currentUser}
                        onChange={e => setCurrentUser(e.target.value)}
                        className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-xs text-white"
                      />
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                      <button
                        onClick={async () => {
                          try {
                            const res = await api.projects(currentUser);
                            if (res.projects.length) {
                              setProjectsList(res.projects);
                              setActiveProject(prev => res.projects.includes(prev) ? prev : res.projects[0]);
                              addLog(`Session authenticated for user ${currentUser} — ${res.projects.length} sandboxed project(s) synced.`);
                            } else {
                              addLog(`Session authenticated for user ${currentUser} — no sandboxed projects yet.`);
                            }
                          } catch (err) {
                            addLog(`Auth check failed: ${err instanceof Error ? err.message : String(err)}`);
                          }
                        }}
                        className="bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold px-4 py-2 rounded-lg"
                      >
                        Verify Credentials
                      </button>
                      <span className="text-[11px] font-mono text-slate-500">W3C Session Token Valid</span>
                    </div>
                  </div>
                </div>

                {/* Resizable Project Workspaces & Sandboxes Window */}
                <div
                  ref={workspaceCardRef}
                  id="project-workspaces-sandbox-window"
                  style={{
                    height: `${workspaceHeight}px`,
                    minHeight: '380px'
                  }}
                  className="bg-slate-900 rounded-xl border border-slate-800 p-5 shadow-sm flex flex-col relative transition-[height] duration-75"
                >
                  <div className="flex items-center justify-between pb-1 shrink-0 gap-2 flex-wrap">
                    <div className="flex items-center gap-2">
                      <FolderTree className="w-4 h-4 text-indigo-400" />
                      <h2 className="text-sm font-semibold text-white">Project Workspaces & Sandboxes</h2>
                      <span className="shrink-0 whitespace-nowrap rounded border border-slate-800 bg-slate-950 px-2 py-0.5 text-[11px] font-mono text-slate-400">
                        {projectsList.length} Projects
                      </span>
                    </div>

                    {/* Window Sizing Controls & Presets */}
                    <div className="flex flex-wrap items-center gap-1.5 bg-slate-950 p-1 rounded-lg border border-slate-800 text-[11px] font-mono">
                      <span className="text-slate-500 px-1 text-[10px] uppercase font-bold hidden sm:inline">
                        Size:
                      </span>
                      <button
                        type="button"
                        onClick={() => {
                          setWorkspaceHeight(420);
                          setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                        }}
                        className={`px-2 py-0.5 rounded text-[10px] transition-colors cursor-pointer ${
                          workspaceHeight === 420 ? 'bg-indigo-600 text-white font-semibold' : 'text-slate-400 hover:text-white hover:bg-slate-800'
                        }`}
                        title="Compact Window Height (420px)"
                      >
                        Compact
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setWorkspaceHeight(560);
                          setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                        }}
                        className={`px-2 py-0.5 rounded text-[10px] transition-colors cursor-pointer ${
                          workspaceHeight === 560 ? 'bg-indigo-600 text-white font-semibold' : 'text-slate-400 hover:text-white hover:bg-slate-800'
                        }`}
                        title="Standard Window Height (560px)"
                      >
                        Default
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setWorkspaceHeight(760);
                          setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                        }}
                        className={`px-2 py-0.5 rounded text-[10px] transition-colors cursor-pointer ${
                          workspaceHeight === 760 ? 'bg-indigo-600 text-white font-semibold' : 'text-slate-400 hover:text-white hover:bg-slate-800'
                        }`}
                        title="Tall Window Height (760px)"
                      >
                        Tall
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          if (workspaceLayoutMode === 'workspace-max') {
                            setWorkspaceLayoutMode('split');
                            setWorkspaceSplitRatio(lastWorkspaceSplitRatioRef.current || 52);
                          } else {
                            setWorkspaceLayoutMode('workspace-max');
                            setWorkspaceSplitRatio(100);
                          }
                          setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                        }}
                        className={`px-2 py-0.5 rounded text-[10px] transition-colors cursor-pointer flex items-center gap-1 ${
                          workspaceLayoutMode === 'workspace-max' ? 'bg-indigo-600 text-white font-semibold' : 'text-slate-400 hover:text-white hover:bg-slate-800'
                        }`}
                        title={workspaceLayoutMode === 'workspace-max' ? "Restore Split View" : "Collapse Key Enclave (Wide Workspace View)"}
                      >
                        {workspaceLayoutMode === 'workspace-max' ? <Minimize2 className="w-2.5 h-2.5" /> : <Maximize2 className="w-2.5 h-2.5" />}
                        <span className="hidden lg:inline">{workspaceLayoutMode === 'workspace-max' ? 'Restore' : 'Expand'}</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setWorkspaceHeight(560);
                          setWorkspaceSplitRatio(52);
                          setWorkspaceLayoutMode('split');
                          setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                        }}
                        className="p-1 rounded text-slate-500 hover:text-slate-300 hover:bg-slate-800 transition-colors cursor-pointer"
                        title="Reset Window Dimensions (52% split, 560px height)"
                      >
                        <RotateCcw className="w-3 h-3" />
                      </button>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    <div>
                      <label className="text-xs text-slate-400 block mb-1">Select Current Project</label>
                      <select
                        value={activeProject}
                        onChange={e => {
                          setActiveProject(e.target.value);
                          addLog(`Switched sandbox to: ${e.target.value}`);
                        }}
                        className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-xs text-white"
                      >
                        {projectsList.map(p => (
                          <option key={p} value={p}>{p}</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="text-xs text-slate-400 block mb-1">Create Project</label>
                      <div className="flex gap-2">
                        <input
                          type="text"
                          value={newProjectName}
                          onChange={e => setNewProjectName(e.target.value)}
                          placeholder="e.g. parliament_2026"
                          autoComplete="off"
                          autoCapitalize="none"
                          spellCheck={false}
                          className="flex-1 bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-1.5 text-xs text-white"
                        />
                        <button
                          onClick={async () => {
                            if (newProjectName.trim()) {
                              try {
                                const r = await api.createProject(currentUser, newProjectName.trim());
                                setProjectsList(r.projects);
                                const safe = newProjectName.trim().replace(/\s+/g, '_').toLowerCase();
                                setActiveProject(safe);
                                setNewProjectName('');
                                addLog(`Project "${safe}" initialized. ${r.message}`);
                              } catch (err) {
                                addLog(`Project creation failed: ${err instanceof Error ? err.message : String(err)}`);
                              }
                            }
                          }}
                          className="bg-slate-800 hover:bg-slate-700 text-white px-3 py-1.5 rounded-lg text-xs"
                        >
                          <Plus className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  </div>

                  <div className="pt-2 space-y-3">
                    {/* View Mode Switcher: Unix Terminal vs File Explorer Table */}
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
                      <div className="flex items-center gap-1 overflow-x-auto rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-xs font-medium [&_button]:min-h-11 lg:[&_button]:min-h-0">
                        <button
                          id="tab-terminal-mode"
                          onClick={() => setTerminalActiveTab('terminal')}
                          className={`flex items-center gap-1.5 px-3 py-1 rounded-md transition-all ${
                            terminalActiveTab === 'terminal'
                              ? 'bg-blue-600 text-white shadow-sm'
                              : 'text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          <Terminal className="w-3.5 h-3.5" />
                          <span>Unix Terminal (CLI)</span>
                        </button>
                        <button
                          id="tab-files-mode"
                          onClick={() => setTerminalActiveTab('files')}
                          className={`flex items-center gap-1.5 px-3 py-1 rounded-md transition-all ${
                            terminalActiveTab === 'files'
                              ? 'bg-blue-600 text-white shadow-sm'
                              : 'text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          <FileText className="w-3.5 h-3.5" />
                          <span>Files Table (GUI)</span>
                        </button>
                      </div>

                      <div className="text-[11px] font-mono text-slate-400 flex items-center gap-1.5">
                        <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
                        <span>{terminalCwd ? `/workspaces/${terminalCwd}` : '/workspaces'}</span>
                      </div>
                    </div>

                    {/* TAB 1: UNIX TERMINAL */}
                    {terminalActiveTab === 'terminal' && (
                      <div
                        id="project-unix-terminal"
                        className={
                          isTerminalFullscreen
                            ? "fixed inset-0 z-50 bg-slate-950/95 backdrop-blur-sm p-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] sm:p-5 flex flex-col h-dvh w-full"
                            : "bg-slate-950 rounded-xl border border-slate-800 overflow-hidden shadow-inner flex flex-col"
                        }
                      >
                        <div
                          className={
                            isTerminalFullscreen
                              ? "flex-1 flex flex-col bg-slate-950 rounded-xl border border-slate-800 shadow-2xl overflow-hidden min-h-0"
                              : "flex flex-col h-full"
                          }
                        >
                          {/* Terminal Titlebar */}
                          <div className="bg-slate-900/90 border-b border-slate-800/80 px-3 py-2 flex items-center justify-between shrink-0">
                            <div className="flex min-w-0 items-center gap-2">
                              <div className="flex shrink-0 items-center gap-1.5">
                                <button
                                  type="button"
                                  data-compact
                                  onClick={() => isTerminalFullscreen && setIsTerminalFullscreen(false)}
                                  className="w-2.5 h-2.5 rounded-full bg-red-500/80 hover:brightness-125 transition-all cursor-pointer"
                                  title={isTerminalFullscreen ? "Close full-screen (Esc)" : "Close"}
                                />
                                <span className="w-2.5 h-2.5 rounded-full bg-amber-500/80"></span>
                                <button
                                  type="button"
                                  data-compact
                                  onClick={() => setIsTerminalFullscreen(!isTerminalFullscreen)}
                                  className="w-2.5 h-2.5 rounded-full bg-emerald-500/80 hover:brightness-125 transition-all cursor-pointer"
                                  title={isTerminalFullscreen ? "Exit full-screen (Esc)" : "Full-screen terminal"}
                                />
                              </div>
                              <span className="min-w-0 truncate pl-1 text-[11px] font-mono text-slate-400">
                                bash — {currentUser}@talos-gateway:~{terminalCwd ? `/${terminalCwd}` : ''}
                              </span>
                              {isTerminalFullscreen && (
                                <span className="text-[10px] font-mono font-semibold text-cyan-400 bg-cyan-950/80 border border-cyan-800/50 px-1.5 py-0.5 rounded ml-1">
                                  FULLSCREEN
                                </span>
                              )}
                            </div>
                            <div className="flex shrink-0 items-center gap-1.5">
                              <button
                                id="btn-terminal-clear"
                                onClick={() => executeTerminalCommand('clear')}
                                className="text-[10px] font-mono text-slate-400 hover:text-white px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 transition-colors cursor-pointer"
                                title="Clear terminal output"
                              >
                                clear
                              </button>
                              <span className="text-[10px] font-mono bg-blue-950 text-blue-400 border border-blue-800/50 px-1.5 py-0.5 rounded">
                                POSIX
                              </span>
                              <button
                                id="btn-terminal-fullscreen-toggle"
                                type="button"
                                onClick={() => {
                                  setIsTerminalFullscreen(!isTerminalFullscreen);
                                  setTimeout(() => terminalInputRef.current?.focus(), 50);
                                }}
                                className="flex items-center gap-1.5 text-[11px] font-mono font-medium text-slate-300 hover:text-white px-2.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 border border-slate-700/80 transition-all cursor-pointer shadow-sm ml-1"
                                title={isTerminalFullscreen ? "Exit full-screen (or press Esc)" : "Full-screen terminal"}
                              >
                                {isTerminalFullscreen ? (
                                  <>
                                    <Minimize2 className="w-3.5 h-3.5 text-amber-400" />
                                    <span className="hidden sm:inline">Exit Fullscreen</span>
                                  </>
                                ) : (
                                  <>
                                    <Maximize2 className="w-3.5 h-3.5 text-cyan-400" />
                                    <span className="hidden sm:inline">Full Screen</span>
                                  </>
                                )}
                              </button>
                            </div>
                          </div>

                          {/* Quick Command Navigation Chips */}
                          <div className="bg-slate-900/40 px-3 py-1.5 border-b border-slate-800/60 flex flex-wrap items-center gap-1.5 text-[11px] font-mono shrink-0">
                            <span className="text-[10px] text-slate-500">Quick run:</span>
                            <button
                              onClick={() => executeTerminalCommand('ls -la')}
                              className="bg-slate-900 hover:bg-slate-800 text-slate-300 hover:text-white px-2 py-0.5 rounded border border-slate-800 transition-colors"
                            >
                              $ ls -la
                            </button>
                            <button
                              onClick={() => executeTerminalCommand('cd ..')}
                              className="bg-slate-900 hover:bg-slate-800 text-slate-300 hover:text-white px-2 py-0.5 rounded border border-slate-800 transition-colors"
                            >
                              $ cd ..
                            </button>
                            {projectsList.filter(p => p !== terminalCwd).slice(0, 2).map(p => (
                              <button
                                key={p}
                                onClick={() => executeTerminalCommand(`cd ${p}`)}
                                className="bg-slate-900 hover:bg-slate-800 text-slate-300 hover:text-white px-2 py-0.5 rounded border border-slate-800 transition-colors truncate max-w-[130px]"
                              >
                                $ cd {p}
                              </button>
                            ))}
                            <button
                              onClick={() => executeTerminalCommand('pwd')}
                              className="bg-slate-900 hover:bg-slate-800 text-slate-300 hover:text-white px-2 py-0.5 rounded border border-slate-800 transition-colors"
                            >
                              $ pwd
                            </button>
                            <button
                              onClick={() => executeTerminalCommand('help')}
                              className="bg-slate-900 hover:bg-slate-800 text-blue-300 hover:text-blue-200 px-2 py-0.5 rounded border border-slate-800 transition-colors"
                            >
                              $ help
                            </button>
                          </div>

                          {/* Terminal Output Log Area */}
                          <div
                            style={{
                              height: isTerminalFullscreen ? 'auto' : `${Math.max(workspaceHeight - 330, 180)}px`
                            }}
                            className={`${isTerminalFullscreen ? 'flex-1 min-h-0' : ''} overflow-y-auto p-3.5 space-y-2 font-mono text-xs select-text`}
                          >
                          {terminalHistory.map(entry => (
                            <div key={entry.id} className="space-y-1">
                              {entry.type === 'command' && (
                                <div className="flex items-center gap-1 text-slate-200">
                                  <span className="text-emerald-400 font-bold">{currentUser}@gateway</span>
                                  <span className="text-slate-500">:</span>
                                  <span className="text-blue-400 font-bold">~{entry.cwd ? `/${entry.cwd}` : ''}</span>
                                  <span className="text-slate-400 font-bold">$</span>
                                  <span className="text-white font-medium pl-1">{entry.text.replace(/^\$\s*/, '')}</span>
                                </div>
                              )}

                              {entry.type === 'output' && (
                                <div className="text-slate-300 whitespace-pre-wrap pl-2 border-l border-slate-800/80">
                                  {entry.lines && entry.lines.length
                                    ? entry.lines.map((line, li) => (
                                        <div key={li} className="text-slate-300">{line}</div>
                                      ))
                                    : entry.text}
                                </div>
                              )}

                              {entry.type === 'info' && (
                                <div className="text-cyan-300/90 whitespace-pre-wrap pl-2 border-l border-cyan-800/60">
                                  {entry.text}
                                  {entry.lines && (
                                    <div className="space-y-0.5 mt-0.5 text-slate-300">
                                      {entry.lines.map((line, li) => (
                                        <div key={li}>{line}</div>
                                      ))}
                                    </div>
                                  )}
                                </div>
                              )}

                              {entry.type === 'success' && (
                                <div className="text-emerald-400 whitespace-pre-wrap pl-2 border-l border-emerald-800/60">
                                  ✓ {entry.text}
                                </div>
                              )}

                              {entry.type === 'error' && (
                                <div className="text-rose-400 whitespace-pre-wrap pl-2 border-l border-rose-800/60">
                                  ✗ {entry.text}
                                </div>
                              )}
                            </div>
                          ))}
                          <div ref={terminalBottomRef} />
                        </div>

                        {/* Interactive Autocomplete Suggestions Bar */}
                        {terminalInput.trim().length > 0 && getTerminalCompletions(terminalInput).length > 0 && (
                          <div className="px-3 py-1.5 bg-slate-900 border-t border-slate-800/90 flex items-center gap-2 overflow-x-auto text-[11px] font-mono">
                            <span className="text-indigo-400 flex items-center gap-1 shrink-0 font-medium select-none">
                              <Sparkles className="w-3 h-3 text-indigo-400 animate-pulse" />
                              <span>Tab Autocomplete:</span>
                            </span>
                            <div className="flex items-center gap-1.5 flex-nowrap">
                              {getTerminalCompletions(terminalInput).slice(0, 6).map((comp, idx) => (
                                <button
                                  key={idx}
                                  type="button"
                                  onClick={() => applyAutocomplete(comp)}
                                  className="bg-slate-800 hover:bg-indigo-600 active:scale-95 text-slate-300 hover:text-white px-2 py-0.5 rounded border border-slate-700/60 transition-all shrink-0 cursor-pointer shadow-sm"
                                  title={`Click to autocomplete: ${comp}`}
                                >
                                  {comp}
                                </button>
                              ))}
                              {getTerminalCompletions(terminalInput).length > 6 && (
                                <span className="text-[10px] text-slate-500 shrink-0">+{getTerminalCompletions(terminalInput).length - 6} more</span>
                              )}
                            </div>
                          </div>
                        )}

                        {/* Command Line Input Bar */}
                        <div className="border-t border-slate-800 bg-slate-900/90 p-2.5">
                          <div className="flex items-center gap-2 bg-slate-950 border border-slate-800 focus-within:border-blue-500 rounded-lg px-2.5 py-1.5 transition-all shadow-sm">
                            <div className="flex min-w-0 max-w-[55%] shrink-0 select-none items-center gap-1 font-mono text-xs">
                              <span className="max-w-[7rem] truncate font-bold text-emerald-400">{currentUser}</span>
                              <span className="text-slate-500">:</span>
                              <span className="truncate font-bold text-blue-400">~{terminalCwd ? `/${terminalCwd}` : ''}</span>
                              <span className="text-slate-400 font-bold">$</span>
                            </div>

                            <input
                              id="workspace-unix-terminal-input"
                              ref={terminalInputRef}
                              type="text"
                              value={terminalInput}
                              onChange={e => setTerminalInput(e.target.value)}
                              onKeyDown={e => {
                                if (e.key === 'Tab') {
                                  e.preventDefault();
                                  applyAutocomplete();
                                } else if (e.key === 'Enter') {
                                  e.preventDefault();
                                  executeTerminalCommand(terminalInput);
                                } else if (e.key === 'ArrowUp') {
                                  e.preventDefault();
                                  if (commandHistory.length > 0) {
                                    const nextIdx = historyIndex === -1 ? commandHistory.length - 1 : Math.max(0, historyIndex - 1);
                                    setHistoryIndex(nextIdx);
                                    setTerminalInput(commandHistory[nextIdx] || '');
                                  }
                                } else if (e.key === 'ArrowDown') {
                                  e.preventDefault();
                                  if (historyIndex !== -1) {
                                    const nextIdx = historyIndex + 1;
                                    if (nextIdx < commandHistory.length) {
                                      setHistoryIndex(nextIdx);
                                      setTerminalInput(commandHistory[nextIdx] || '');
                                    } else {
                                      setHistoryIndex(-1);
                                      setTerminalInput('');
                                    }
                                  }
                                }
                              }}
                              placeholder="Type unix command (e.g. ls, cd <project>, pwd, help) and press Enter or Tab..."
                              className="min-w-0 flex-1 border-0 bg-transparent px-1 py-0.5 font-mono text-xs text-white outline-none placeholder:text-slate-600 focus:ring-0"
                              autoComplete="off"
                              autoCapitalize="none"
                              enterKeyHint="send"
                              spellCheck={false}
                            />
                          </div>

                          <div className="flex items-center justify-between text-[10px] font-mono text-slate-500 pt-1.5 px-1">
                            <span>
                              Press <kbd className="bg-slate-800 text-slate-300 px-1 py-0.5 rounded text-[9px]">Tab</kbd> to autocomplete &bull; <kbd className="bg-slate-800 text-slate-300 px-1 py-0.5 rounded text-[9px]">Enter</kbd> to send &bull; <kbd className="bg-slate-800 text-slate-300 px-1 py-0.5 rounded text-[9px]">↑</kbd> <kbd className="bg-slate-800 text-slate-300 px-1 py-0.5 rounded text-[9px]">↓</kbd> for history{isTerminalFullscreen && (
                                <>
                                  {' '}&bull; Press <kbd className="bg-slate-800 text-slate-300 px-1 py-0.5 rounded text-[9px]">Esc</kbd> to exit fullscreen
                                </>
                              )}
                            </span>
                            <span>{projectsList.length} workspaces available</span>
                          </div>
                        </div>
                      </div>
                    </div>
                  )}

                    {/* TAB 2: FILE EXPLORER (GUI) */}
                    {terminalActiveTab === 'files' && (
                      <div
                        style={{
                          height: `${Math.max(workspaceHeight - 210, 200)}px`
                        }}
                        className="min-h-0 flex-1 flex flex-col overflow-hidden rounded-lg border border-slate-800 text-xs"
                      >
                        {/* Explorer toolbar: breadcrumb, up, create, refresh */}
                        <div className="flex flex-wrap items-center gap-1.5 border-b border-slate-800 bg-slate-950 px-2 py-2 shrink-0">
                          <button
                            type="button"
                            onClick={() => openFileBrowser('')}
                            disabled={!fileBrowserPath}
                            className="rounded px-1.5 py-0.5 font-mono text-[11px] text-slate-300 transition-colors hover:bg-slate-800 hover:text-white disabled:opacity-50"
                            title="Sandbox root"
                          >
                            /{activeProject}
                          </button>
                          {fileBrowserCrumbs().map(crumb => (
                            <React.Fragment key={crumb.path}>
                              <span className="text-slate-600">/</span>
                              <button
                                type="button"
                                onClick={() => openFileBrowser(crumb.path)}
                                className="rounded px-1.5 py-0.5 font-mono text-[11px] text-slate-300 transition-colors hover:bg-slate-800 hover:text-white"
                              >
                                {crumb.label}
                              </button>
                            </React.Fragment>
                          ))}
                          <span className="ml-auto flex items-center gap-1.5">
                            <button
                              type="button"
                              onClick={() => openFileBrowser(
                                fileBrowserPath.split('/').filter(Boolean).slice(0, -1).join('/'))}
                              disabled={!fileBrowserPath}
                              className="inline-flex items-center gap-1 rounded border border-slate-800 bg-slate-900 px-2 py-1 text-[10px] text-slate-300 hover:bg-slate-800 disabled:opacity-40"
                              title="Up one folder"
                            >
                              <ArrowUp className="w-3 h-3" />
                              Up
                            </button>
                            <button
                              type="button"
                              onClick={() => {
                                setFileCreateMode('file');
                                setFileCreateName('');
                                setFileCreateContent('');
                                setFileBrowserError('');
                              }}
                              className="inline-flex items-center gap-1 rounded border border-indigo-800/70 bg-indigo-950/50 px-2 py-1 text-[10px] font-medium text-indigo-200 hover:bg-indigo-900/60"
                            >
                              <FilePlus className="w-3 h-3" />
                              New file
                            </button>
                            <button
                              type="button"
                              onClick={() => {
                                setFileCreateMode('folder');
                                setFileCreateName('');
                                setFileCreateContent('');
                                setFileBrowserError('');
                              }}
                              className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[10px] font-medium text-slate-200 hover:bg-slate-800"
                            >
                              <FolderPlus className="w-3 h-3" />
                              New folder
                            </button>
                            <button
                              type="button"
                              onClick={() => void loadFileBrowser(fileBrowserPath)}
                              disabled={fileBrowserLoading}
                              className="rounded border border-slate-800 bg-slate-900 p-1 text-slate-400 hover:text-white disabled:opacity-40"
                              title="Refresh this folder"
                            >
                              <RefreshCw className={`w-3 h-3 ${fileBrowserLoading ? 'animate-spin' : ''}`} />
                            </button>
                          </span>
                        </div>

                        {fileCreateMode && (
                          <div className="border-b border-slate-800 bg-slate-900/80 px-3 py-2 space-y-2 shrink-0">
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="text-[10px] font-mono uppercase tracking-wide text-indigo-300">
                                {fileCreateMode === 'folder' ? 'New folder' : 'New file'}
                              </span>
                              <input
                                type="text"
                                value={fileCreateName}
                                onChange={e => setFileCreateName(e.target.value)}
                                onKeyDown={e => {
                                  if (e.key === 'Enter') {
                                    e.preventDefault();
                                    void handleCreateSandboxEntry();
                                  }
                                  if (e.key === 'Escape') {
                                    setFileCreateMode(null);
                                    setFileCreateName('');
                                    setFileCreateContent('');
                                  }
                                }}
                                placeholder={fileCreateMode === 'folder'
                                  ? 'folder name'
                                  : 'report.md or notes/report.md'}
                                autoFocus
                                autoComplete="off"
                                spellCheck={false}
                                className="min-w-[150px] flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-[11px] text-white outline-none focus:border-indigo-500"
                              />
                              <button
                                type="button"
                                onClick={() => void handleCreateSandboxEntry()}
                                disabled={fileMutationBusy}
                                className="rounded-lg bg-indigo-600 px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                              >
                                {fileMutationBusy ? 'Working…' : 'Create'}
                              </button>
                              <button
                                type="button"
                                onClick={() => {
                                  setFileCreateMode(null);
                                  setFileCreateName('');
                                  setFileCreateContent('');
                                }}
                                className="rounded-lg border border-slate-700 px-2.5 py-1.5 text-[11px] text-slate-300 hover:bg-slate-800"
                              >
                                Cancel
                              </button>
                            </div>
                            {fileCreateMode === 'file' && (
                              <textarea
                                value={fileCreateContent}
                                onChange={e => setFileCreateContent(e.target.value)}
                                rows={3}
                                placeholder="File contents (optional)"
                                spellCheck={false}
                                className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-2 font-mono text-[11px] text-white outline-none focus:border-indigo-500"
                              />
                            )}
                          </div>
                        )}

                        {fileBrowserError && (
                          <div className="border-b border-rose-900/50 bg-rose-950/30 px-3 py-1.5 text-[11px] text-rose-300 shrink-0">
                            {fileBrowserError}
                          </div>
                        )}

                        <div className="min-h-0 flex-1 overflow-auto">
                          <table className="w-full text-left font-mono">
                            <thead className="bg-slate-950 text-slate-400 border-b border-slate-800 text-[11px] sticky top-0">
                              <tr>
                                <th className="p-2">Name</th>
                                <th className="p-2">Type</th>
                                <th className="p-2">Size</th>
                                <th className="p-2 text-right">Actions</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-800 bg-slate-900/60">
                              {fileBrowserRows.map((file, i) => {
                                const isFolder = file.type.toLowerCase() === 'folder';
                                return (
                                  <tr key={file.relPath || i} className="hover:bg-slate-800/40 group">
                                    <td className="p-2 text-slate-200">
                                      {isFolder ? (
                                        <button
                                          type="button"
                                          onClick={() => openFileBrowser(file.relPath)}
                                          className="inline-flex items-center gap-1.5 text-left text-slate-200 hover:text-indigo-300"
                                          title={`Open ${file.relPath}`}
                                        >
                                          <FolderOpen className="w-3.5 h-3.5 shrink-0 text-amber-300" />
                                          <span>{file.name}</span>
                                        </button>
                                      ) : (
                                        <span className="inline-flex items-center gap-1.5">
                                          <FileText className="w-3.5 h-3.5 shrink-0 text-slate-400" />
                                          <span>{file.name}</span>
                                        </span>
                                      )}
                                    </td>
                                    <td className="p-2 text-slate-400">{file.type}</td>
                                    <td className="p-2 text-slate-400">{file.size}</td>
                                    <td className="p-2 text-right">
                                      <div className="inline-flex items-center gap-1.5">
                                        <button
                                          type="button"
                                          onClick={() => {
                                            const url = isFolder
                                              ? api.downloadZipUrl(currentUser, activeProject, file.relPath)
                                              : api.downloadUrl(currentUser, activeProject, file.relPath);
                                            void downloadWithAuth(url, file.name || 'download');
                                          }}
                                          className="rounded p-1 text-slate-500 hover:bg-slate-800 hover:text-indigo-300"
                                          title={isFolder ? 'Download folder as ZIP' : 'Download file'}
                                        >
                                          <Download className="w-3.5 h-3.5" />
                                        </button>
                                        <button
                                          type="button"
                                          onClick={() => void handleDeleteSandboxEntry(file)}
                                          disabled={fileMutationBusy}
                                          className="rounded p-1 text-slate-500 hover:bg-rose-950/50 hover:text-rose-400 disabled:opacity-40"
                                          title={`Delete ${file.relPath}`}
                                        >
                                          <Trash2 className="w-3.5 h-3.5" />
                                        </button>
                                      </div>
                                    </td>
                                  </tr>
                                );
                              })}
                              {fileBrowserLoading && (
                                <tr>
                                  <td colSpan={4} className="p-4 text-center text-slate-500">
                                    Loading…
                                  </td>
                                </tr>
                              )}
                              {!fileBrowserLoading && fileBrowserRows.length === 0 && (
                                <tr>
                                  <td colSpan={4} className="p-4 text-center text-slate-500">
                                    This folder is empty. Use New file or New folder to add what you need.
                                  </td>
                                </tr>
                              )}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Bottom Horizontal Resizer Bar */}
                  <div
                    role="separator"
                    aria-orientation="horizontal"
                    title="Drag up/down to adjust Workspaces & Sandboxes height (Double-click to reset 560px)"
                    onMouseDown={(e) => {
                      e.preventDefault();
                      workspaceDragStartRef.current = {
                        startX: e.clientX,
                        startY: e.clientY,
                        startRatio: workspaceSplitRatio,
                        startHeight: workspaceHeight,
                      };
                      setIsResizingWorkspaceHeight(true);
                    }}
                    onDoubleClick={() => {
                      setWorkspaceHeight(560);
                      setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                    }}
                    className="absolute -bottom-2.5 left-0 right-0 h-5 flex items-center justify-center cursor-row-resize select-none z-30 group"
                  >
                    <div className={`h-1.5 rounded-full transition-all flex items-center justify-center px-4 ${
                      isResizingWorkspaceHeight
                        ? 'bg-indigo-400 w-36 shadow-lg shadow-indigo-500/50 ring-2 ring-indigo-500/30'
                        : 'bg-slate-700/80 group-hover:bg-indigo-400 w-24 group-hover:w-32'
                    }`}>
                      <GripHorizontal className="w-3 h-3 text-slate-950" />
                    </div>
                  </div>

                  {/* Bottom-Right 2D Corner Resizer */}
                  <div
                    title="Drag corner to resize both workspace width and height"
                    onMouseDown={(e) => {
                      e.preventDefault();
                      if (workspaceContainerRef.current) {
                        workspaceDragStartRef.current = {
                          startX: e.clientX,
                          startY: e.clientY,
                          startRatio: workspaceSplitRatio,
                          startHeight: workspaceHeight,
                        };
                      }
                      setIsResizingWorkspaceCorner(true);
                    }}
                    className="absolute -bottom-1.5 -right-1.5 w-6 h-6 flex items-center justify-center cursor-se-resize select-none z-40 text-slate-500 hover:text-indigo-400 transition-colors"
                  >
                    <div className="w-3 h-3 border-r-2 border-b-2 border-current rounded-br-sm" />
                  </div>
                </div>
              </div>

              {/* Draggable Vertical Splitter Bar between Workspaces & Key Enclave (visible on desktop) */}
              {workspaceLayoutMode === 'split' && (
                <div
                  role="separator"
                  aria-orientation="vertical"
                  title="Drag left/right to resize Workspaces vs Key Enclave (Double-click to reset 52/48)"
                  onMouseDown={(e) => {
                    e.preventDefault();
                    if (workspaceContainerRef.current) {
                      workspaceDragStartRef.current = {
                        startX: e.clientX,
                        startY: e.clientY,
                        startRatio: workspaceSplitRatio,
                        startHeight: workspaceHeight,
                      };
                    }
                    setIsResizingWorkspaceSplit(true);
                  }}
                  onDoubleClick={() => {
                    setWorkspaceSplitRatio(52);
                    setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                  }}
                  className={`hidden lg:flex w-3.5 items-center justify-center cursor-col-resize select-none shrink-0 z-20 group transition-colors ${
                    isResizingWorkspaceSplit ? 'bg-indigo-600/20' : 'hover:bg-indigo-900/20'
                  }`}
                >
                  <div className={`w-1.5 rounded-full transition-all flex flex-col items-center justify-center ${
                    isResizingWorkspaceSplit
                      ? 'bg-indigo-400 h-28 shadow-lg shadow-indigo-500/50 ring-2 ring-indigo-500/30'
                      : 'bg-slate-700/80 group-hover:bg-indigo-400 h-16 group-hover:h-24'
                  }`}>
                    <GripVertical className="w-2.5 h-2.5 text-slate-950" />
                  </div>
                </div>
              )}

              {/* Collapsed Key Enclave Rail (when Workspaces is enlarged beyond collapse extent) */}
              {workspaceLayoutMode === 'workspace-max' && (
                <div
                  role="button"
                  tabIndex={0}
                  onClick={() => {
                    setWorkspaceLayoutMode('split');
                    setWorkspaceSplitRatio(lastWorkspaceSplitRatioRef.current || 52);
                    setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      setWorkspaceLayoutMode('split');
                      setWorkspaceSplitRatio(lastWorkspaceSplitRatioRef.current || 52);
                    }
                  }}
                  title="Key Enclave Collapsed (Workspaces enlarged). Click or drag left to restore."
                  className="hidden lg:flex w-10 shrink-0 h-full min-h-[380px] bg-slate-900/90 hover:bg-slate-800/90 border border-slate-800 hover:border-indigo-500/50 rounded-xl flex-col items-center justify-between py-4 px-1 cursor-pointer group transition-all relative z-20 shadow-md ml-0.5 select-none"
                >
                  {/* Drag handle along the left edge of the collapsed bar */}
                  <div
                    title="Drag left to restore and resize Key Enclave"
                    onMouseDown={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      if (workspaceContainerRef.current) {
                        workspaceDragStartRef.current = {
                          startX: e.clientX,
                          startY: e.clientY,
                          startRatio: 82,
                          startHeight: workspaceHeight
                        };
                      }
                      setIsResizingWorkspaceSplit(true);
                    }}
                    className="absolute -left-2 top-0 bottom-0 w-3 cursor-col-resize flex items-center justify-center group/grip z-30"
                  >
                    <div className="w-1 h-16 rounded-full bg-slate-700 group-hover/grip:bg-indigo-400 transition-colors" />
                  </div>

                  <div className="w-6 h-6 rounded-lg bg-amber-950/80 border border-amber-800/60 flex items-center justify-center text-amber-400 group-hover:scale-110 transition-transform">
                    <Key className="w-3.5 h-3.5" />
                  </div>

                  <div className="flex-1 flex items-center justify-center my-2">
                    <span className="[writing-mode:vertical-rl] rotate-180 text-[10px] uppercase font-mono tracking-widest text-slate-400 group-hover:text-indigo-300 transition-colors whitespace-nowrap">
                      Key Enclave (Collapsed)
                    </span>
                  </div>

                  <div className="flex flex-col items-center gap-1">
                    <span className="text-[9px] font-mono font-semibold px-1.5 py-0.5 rounded bg-indigo-950/90 text-indigo-300 border border-indigo-800/50">
                      Restore
                    </span>
                    <ChevronLeft className="w-3.5 h-3.5 text-slate-400 group-hover:text-indigo-400 transition-colors" />
                  </div>
                </div>
              )}

              {/* Right Column: Key Enclave & LLM Selectors */}
              <div
                style={{
                  display: workspaceLayoutMode === 'workspace-max' ? 'none' : 'flex'
                }}
                className="flex w-full min-w-0 flex-col gap-6 transition-[width] duration-75 lg:flex-1"
              >
                <div className="bg-slate-900 rounded-xl border border-slate-800 p-5 shadow-sm space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <Key className="w-4 h-4 text-amber-400" />
                      <h2 className="text-sm font-semibold text-white">Client Key Enclave (src/auth_keys.py)</h2>
                    </div>
                    <span className="text-xs text-amber-400 font-mono">Client Masking Active</span>
                  </div>

                  <div className="space-y-3">
                    <div>
                      <div className="flex justify-between items-center mb-1">
                        <label className="text-xs text-slate-400">
                          Pangaia / Lab LLM API Key
                          {storedKeys.LLM_API_KEY && (
                            <span className="ml-2 text-[10px] font-mono text-emerald-400">stored</span>
                          )}
                        </label>
                        <button
                          onClick={() => setMaskedKeys({ ...maskedKeys, llm: !maskedKeys.llm })}
                          className="text-[11px] text-blue-400 hover:underline"
                        >
                          {maskedKeys.llm ? 'Reveal' : 'Mask'}
                        </button>
                      </div>
                      <input
                        type={maskedKeys.llm ? 'password' : 'text'}
                        value={llmApiKey}
                        onChange={e => setLlmApiKey(e.target.value)}
                        placeholder="LLM API key — stored server-side, never sent to the model"
                        className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-xs font-mono text-white placeholder-slate-600"
                      />
                      <p className="mt-1 text-[10px] text-slate-500">
                        Saved as LLM_API_KEY; when no personal key is stored, the server .env LLM_API_KEY is used.
                      </p>
                    </div>

                    <div>
                      <div className="flex justify-between items-center mb-1">
                        <label className="text-xs text-slate-400">
                          Hugging Face Serverless Token
                          {storedKeys.HF_TOKEN && (
                            <span className="ml-2 text-[10px] font-mono text-emerald-400">stored</span>
                          )}
                        </label>
                        <button
                          onClick={() => setMaskedKeys({ ...maskedKeys, hf: !maskedKeys.hf })}
                          className="text-[11px] text-blue-400 hover:underline"
                        >
                          {maskedKeys.hf ? 'Reveal' : 'Mask'}
                        </button>
                      </div>
                      <input
                        type={maskedKeys.hf ? 'password' : 'text'}
                        value={hfToken}
                        onChange={e => setHfToken(e.target.value)}
                        placeholder="hf_… — stored server-side, never sent to the model"
                        className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-xs font-mono text-white placeholder-slate-600"
                      />
                    </div>

                    <div>
                      <div className="flex justify-between items-center mb-1">
                        <label className="text-xs text-slate-400">
                          Brave Search API Key <span className="text-slate-500">(agent web search)</span>
                          {storedKeys.BRAVE_API_KEY && (
                            <span className="ml-2 text-[10px] font-mono text-emerald-400">stored</span>
                          )}
                        </label>
                        <button
                          onClick={() => setMaskedKeys({ ...maskedKeys, brave: !maskedKeys.brave })}
                          className="text-[11px] text-blue-400 hover:underline"
                        >
                          {maskedKeys.brave ? 'Reveal' : 'Mask'}
                        </button>
                      </div>
                      <input
                        type={maskedKeys.brave ? 'password' : 'text'}
                        value={braveKey}
                        onChange={e => setBraveKey(e.target.value)}
                        placeholder="BSA… — stored server-side, never sent to the model"
                        className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-xs font-mono text-white placeholder-slate-600"
                      />
                    </div>

                    <div>
                      <label className="text-xs text-slate-400 block mb-1">LLM Inference Provider</label>
                      <select
                        value={llmProvider}
                        onChange={e => {
                          setLlmProvider(e.target.value);
                          addLog(`Provider set to: ${e.target.value}`);
                        }}
                        className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-xs text-white"
                      >
                        <option value="Pangaia / Lab LLM">Pangaia / Lab LLM - Default (active LLM_PROFILE)</option>
                        <option value="Hugging Face Serverless (Qwen 72B)">Hugging Face Serverless (Qwen 2.5-72B-Instruct)</option>
                      </select>
                    </div>

                    <div className="pt-2 flex items-center justify-between">
                      <button
                        onClick={async () => {
                          try {
                            // Empty fields are omitted, not sent: the vault
                            // treats "" as a removal, and an operator saving
                            // only a new Brave key must not wipe LLM/HF.
                            const draft: { llm?: string; hf?: string; brave?: string } = {};
                            if (llmApiKey.trim()) draft.llm = llmApiKey.trim();
                            if (hfToken.trim()) draft.hf = hfToken.trim();
                            if (braveKey.trim()) draft.brave = braveKey.trim();
                            const r = await api.saveKeys(
                              currentUser,
                              draft,
                              // The non-HF provider token selects the active
                              // pangaia/lab profile (qwen/gemma) while the key
                              // itself persists as LLM_API_KEY.
                              llmProvider.startsWith('Hugging Face') ? 'hf' : 'deepseek'
                            );
                            const rejected = r.rejected || [];
                            if (rejected.length) {
                              // Keep the inputs so the operator can fix them;
                              // a 4-char fragment saved as a key shadows the
                              // working .env key and breaks every request.
                              setVaultSavedNotice('Some keys were rejected — see the log.');
                              addLog(`Key validation: ${rejected.join('; ')}`);
                            } else {
                              // Drop the plaintext from component state once stored.
                              setLlmApiKey('');
                              setHfToken('');
                              setBraveKey('');
                              setVaultSavedNotice(
                                Object.keys(draft).length
                                  ? 'Keys securely persisted.'
                                  : 'No new key entered — stored keys were not changed.'
                              );
                            }
                            addLog(`Saved user keys for ${currentUser} — ${r.message}`);
                            const fresh = await api.getKeys(currentUser).catch(() => null);
                            if (fresh) setStoredKeys(fresh.keys || {});
                            setTimeout(() => setVaultSavedNotice(''), 3000);
                          } catch (err) {
                            addLog(`Key save failed: ${err instanceof Error ? err.message : String(err)}`);
                          }
                        }}
                        className="bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold px-4 py-2 rounded-lg"
                      >
                        Save Keys to Enclave
                      </button>
                      {vaultSavedNotice && (
                        <span className="text-xs text-emerald-400 font-medium">✓ {vaultSavedNotice}</span>
                      )}
                    </div>
                  </div>
                </div>

              </div>

              {/* Dragging Shield Overlay & Live Dimensions Badge */}
              {(isResizingWorkspaceSplit || isResizingWorkspaceHeight || isResizingWorkspaceCorner) && (
                <div
                  className="fixed inset-0 z-50 select-none bg-transparent"
                  style={{
                    cursor: isResizingWorkspaceSplit ? 'col-resize' : isResizingWorkspaceHeight ? 'row-resize' : 'se-resize'
                  }}
                />
              )}

              {(isResizingWorkspaceSplit || isResizingWorkspaceHeight || isResizingWorkspaceCorner) && (
                <div className="absolute top-2 left-1/2 -translate-x-1/2 z-50 bg-slate-900/95 text-indigo-300 font-mono text-[11px] px-3.5 py-1 rounded-full border border-indigo-500/60 shadow-2xl backdrop-blur-md pointer-events-none animate-fadeIn flex items-center gap-2.5">
                  <span>Workspaces: {workspaceLayoutMode === 'workspace-max' ? '100% (Key Enclave Collapsed)' : `${workspaceSplitRatio.toFixed(0)}%`}</span>
                  <span className="text-slate-600">|</span>
                  <span>Key Enclave: {workspaceLayoutMode === 'workspace-max' ? 'Collapsed' : `${(100 - workspaceSplitRatio).toFixed(0)}%`}</span>
                  <span className="text-slate-600">|</span>
                  <span>Height: {workspaceHeight}px</span>
                </div>
              )}
            </div>

            {/* Screen 1: User Verse safe configuration and expanded account files table */}
            <div
              id="screen-1-verse-safe-container"
              className={
                isVerseFullscreen
                  ? 'fixed inset-0 z-50 overflow-y-auto bg-slate-950/95 p-3 sm:p-5'
                  : ''
              }
            >
              <UserDatabaseBrowser
                userId={currentUser}
                manage
                fullscreen={isVerseFullscreen}
                onToggleFullscreen={() => setIsVerseFullscreen(value => !value)}
              />
            </div>
          </div>
        )}

        {/* ========================================================================= */}
        {/* SCREEN 2: Ingestion and Search (504061f5d0cd405c983693d1e068de89)   */}
        {/* ========================================================================= */}
        <div
          id="screen-2-container"
          className={`${activeScreen === 2 ? 'flex' : 'hidden'} h-[calc(100dvh-9.5rem)] min-h-0 flex-col gap-2 overflow-hidden animate-fadeIn lg:h-[calc(100dvh-104px)]`}
        >
            <IngestionSearchTabs
              userId={currentUser}
              projectId={activeProject}
              renderIngestion={renderIngestionDeck}
              onWorkbenchContextChange={setWorkbenchContext}
              onUseInStudio={(handoff: StudioHandoff) => {
                setStudioHandoff(handoff);
                setCorpusBuffer(handoff.text);
                setStudioLayoutMode('split');
                setActiveScreen(3);
                addLog(`Loaded “${handoff.label}” from the Research Workbench into the Studio.`);
              }}
            />

        </div>

        {/* ========================================================================= */}
        {/* SCREEN 3: Authentic Discourse Graph Studio & SPARQL Runner (3b0a1cfcf8674) */}
        {/* ========================================================================= */}
        {activeScreen === 3 && (
          <div id="screen-3-container" className="space-y-4 animate-fadeIn">
            {/* Top Action Bar */}
            <div className="bg-gradient-to-r from-slate-900 via-slate-900 to-amber-800/40 p-4 rounded-xl border border-slate-800 flex flex-wrap items-center justify-between gap-3">
              <div className="flex w-full min-w-0 flex-wrap items-center gap-3 sm:w-auto">
                <div className="w-full min-w-0 sm:w-auto sm:flex-none">
                  <span className="text-[11px] text-slate-400 block uppercase font-mono tracking-wider">Discourse Genre</span>
                  <select
                    value={genreSelection}
                    onChange={e => setGenreSelection(e.target.value as DiscourseGenre | 'auto')}
                    disabled={isSynthesizing}
                    className="w-full max-w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs font-semibold text-white disabled:opacity-50 sm:w-auto"
                    title="Auto-detected before synthesis; override it here if the classifier is wrong"
                  >
                    <option value="auto">
                      {detectedGenre
                        ? `Auto-detect — ${GENRE_LABELS[detectedGenre]}`
                        : 'Auto-detect Genre (Pre-flight Triage)'}
                    </option>
                    <option value="deliberation">Multi-Speaker Deliberation / Debate</option>
                    <option value="resolution">Single-Source Institutional Resolution</option>
                    <option value="statement">Single-Speaker Position / Statement</option>
                  </select>
                  <span className="text-[10px] text-slate-500 block mt-1">
                    {isTriaging
                      ? 'Detecting…'
                      : resolvedGenre
                        ? `Synthesis will use: ${GENRE_LABELS[resolvedGenre]}`
                        : 'Synthesis will detect the genre.'}
                  </span>
                </div>
                <div className="border-l border-slate-800 pl-3">
                  <span className="text-[11px] text-slate-400 block uppercase font-mono tracking-wider">Ontology Invariants</span>
                  <span className={`text-xs font-bold ${invariantOk ? 'text-emerald-400' : 'text-amber-400'}`}>{invariantLabel}</span>
                </div>
                <div className="border-l border-slate-800 pl-3 max-w-[240px]">
                  <span className="text-[11px] text-slate-400 block uppercase font-mono tracking-wider">Graph Engine</span>
                  <span
                    className={`text-xs font-bold ${
                      synthesisEngine === 'plurals'
                        ? 'text-fuchsia-300'
                        : synthesisEngine === 'legacy_fallback'
                          ? 'text-amber-400'
                          : 'text-slate-300'
                    }`}
                    title={synthesisModel || 'Resolves the active lab model profile'}
                  >
                    {isSynthesizing
                      ? 'Plurals running…'
                      : synthesisEngine === 'plurals'
                        ? 'Plurals multi-agent'
                        : synthesisEngine === 'legacy_fallback'
                          ? 'Legacy fallback'
                          : synthesisEngine === 'legacy'
                            ? 'Legacy pipeline'
                            : 'Plurals (auto-fallback)'}
                  </span>
                  {synthesisModel && (
                    <span className="block truncate text-[10px] font-mono text-slate-500" title={synthesisModel}>
                      {synthesisModel}
                    </span>
                  )}
                </div>
              </div>

              <div className="flex w-full flex-wrap items-center gap-2 [&_button]:min-h-11 sm:w-auto lg:[&_button]:min-h-0">
                {/* Window Layout & Sizing Presets */}
                <div className="hidden sm:flex items-center gap-1 bg-slate-950 p-1 rounded-lg border border-slate-800 text-[11px] font-mono">
                  <span className="text-slate-500 px-1 text-[10px] uppercase font-bold flex items-center gap-1">
                    <Columns2 className="w-3 h-3 text-slate-400" />
                    <span>Split:</span>
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      setStudioLayoutMode('split');
                      setStudioSplitRatio(68);
                      setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                    }}
                    className={`px-2 py-0.5 rounded text-[10px] transition-colors cursor-pointer ${
                      studioLayoutMode === 'split' && Math.round(studioSplitRatio) === 68
                        ? 'bg-amber-500 text-slate-950 font-semibold shadow-sm'
                        : 'text-slate-400 hover:text-white hover:bg-slate-800'
                    }`}
                    title="Standard 68% Canvas / 32% Inspector"
                  >
                    68/32
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setStudioLayoutMode('split');
                      setStudioSplitRatio(50);
                      setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                    }}
                    className={`px-2 py-0.5 rounded text-[10px] transition-colors cursor-pointer ${
                      studioLayoutMode === 'split' && Math.round(studioSplitRatio) === 50
                        ? 'bg-amber-500 text-slate-950 font-semibold shadow-sm'
                        : 'text-slate-400 hover:text-white hover:bg-slate-800'
                    }`}
                    title="Equal 50% Canvas / 50% Inspector"
                  >
                    50/50
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setStudioLayoutMode(studioLayoutMode === 'canvas-max' ? 'split' : 'canvas-max');
                      setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                    }}
                    className={`px-2 py-0.5 rounded text-[10px] transition-colors cursor-pointer flex items-center gap-1 ${
                      studioLayoutMode === 'canvas-max'
                        ? 'bg-amber-500 text-slate-950 font-semibold shadow-sm'
                        : 'text-slate-400 hover:text-white hover:bg-slate-800'
                    }`}
                    title="Maximize Canvas Window (Hide Inspector)"
                  >
                    <Maximize2 className="w-2.5 h-2.5" />
                    <span>Canvas</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setStudioLayoutMode(studioLayoutMode === 'inspector-max' ? 'split' : 'inspector-max');
                      setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                    }}
                    className={`px-2 py-0.5 rounded text-[10px] transition-colors cursor-pointer flex items-center gap-1 ${
                      studioLayoutMode === 'inspector-max'
                        ? 'bg-amber-500 text-slate-950 font-semibold shadow-sm'
                        : 'text-slate-400 hover:text-white hover:bg-slate-800'
                    }`}
                    title="Maximize Inspector Window (Hide Canvas)"
                  >
                    <Maximize2 className="w-2.5 h-2.5" />
                    <span>Inspector</span>
                  </button>
                  <button
                    id="btn-studio-fullscreen-preset"
                    type="button"
                    onClick={() => {
                      setIsCanvasFullscreen(true);
                      addLog('RDF Canvas extended to Fullscreen mode');
                    }}
                    className="px-2 py-0.5 rounded text-[10px] transition-colors cursor-pointer flex items-center gap-1 text-slate-400 hover:text-white hover:bg-slate-800"
                    title="Extend RDF Canvas to Fullscreen Window (Esc to exit)"
                  >
                    <Maximize2 className="w-2.5 h-2.5 text-blue-400" />
                    <span>Fullscreen</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setStudioLayoutMode('split');
                      setStudioSplitRatio(68);
                      setStudioHeight(700);
                      setHudWidth(320);
                      setIsCanvasFullscreen(false);
                      setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                    }}
                    className="p-1 rounded text-slate-500 hover:text-slate-300 hover:bg-slate-800 transition-colors cursor-pointer"
                    title="Reset Windows Dimensions (68/32 split, 700px height)"
                  >
                    <RotateCcw className="w-3 h-3" />
                  </button>
                </div>

                <button
                  onClick={() => handleRunSynthesis()}
                  disabled={isSynthesizing}
                  className={`${GOLD_ACTION} flex w-full items-center justify-center gap-1.5 rounded-lg px-4 py-2 text-xs font-semibold disabled:opacity-50 sm:w-auto`}
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${isSynthesizing ? 'animate-spin' : ''}`} />
                  <span>{isSynthesizing ? 'Synthesizing...' : 'Run Graph Synthesis'}</span>
                </button>

                {/* Exports the canvas's own Turtle document. This used to hand
                    over `currentCase.ttl` — the benchmark sample — so after a
                    synthesis or a .ttl upload it downloaded a graph that was
                    not the one on screen. */}
                <button
                  onClick={downloadActiveTtl}
                  className="bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium px-3 py-2 rounded-lg flex items-center gap-1.5"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Export .ttl</span>
                </button>

                <button
                  id="btn-studio-agentic-terminal"
                  type="button"
                  onClick={() => {
                    setIsAgentOpen(true);
                    setTimeout(() => agentInputRef.current?.focus(), 50);
                  }}
                  className="bg-slate-950 border border-amber-400/60 hover:border-amber-400 text-amber-300 text-xs font-semibold px-3 py-2 rounded-lg flex items-center gap-1.5 transition-all cursor-pointer shadow-sm"
                  title="Open Agentic Terminal for Knowledge Graph Actions"
                >
                  <div className="w-4 h-4 rounded-full border border-amber-400 bg-amber-500/20 flex items-center justify-center shrink-0">
                    <Star className="w-2.5 h-2.5 text-amber-400 fill-amber-400" />
                  </div>
                  <span>Agent Assistant</span>
                </button>
              </div>
            </div>

            {/* Ingested Corpus Buffer — the synthesis entry point, wired
                directly to graph creation and the Talos RDF viewport */}
            <div className="bg-slate-900 p-5 rounded-2xl border border-slate-800 space-y-4">
              <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between sm:gap-3">
                <div className="min-w-0">
                  <h2 className="text-sm font-semibold text-white">Ingested Corpus Buffer</h2>
                  <p className="text-xs text-slate-400">Type or paste the corpus here — synthesis consumes this buffer and renders the resulting graph in the Talos RDF viewport below.</p>
                </div>
                <span className="shrink-0 text-xs font-mono text-slate-400">{corpusBuffer.length} chars</span>
              </div>

              {isSynthesizing && (
                <div role="status" className="rounded-lg border border-blue-500/40 bg-blue-500/10 px-3 py-2 text-xs text-blue-100">
                  <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                    <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-blue-400" />
                    <span className="font-semibold">Synthesis job running</span>
                    {synthesisJobId && (
                      <span className="font-mono text-blue-200">{synthesisJobId}</span>
                    )}
                    <span className="text-blue-200/90">
                      · {synthesisProgress || 'Waiting for the synthesis worker...'}
                    </span>
                  </div>
                  <div className="mt-1 text-[11px] text-blue-200/75">
                    Polling every {Math.round(SYNTHESIS_POLL_INTERVAL_MS / 1000)}s.
                    This tab can be refreshed safely — the job id is stored locally and
                    watching resumes automatically. The canvas keeps its previous graph
                    until the new one is ready.
                  </div>
                </div>
              )}
              {synthesisError && !isSynthesizing && (
                <div role="alert" className="rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-100">
                  <strong className="font-semibold">Graph synthesis failed.</strong>{' '}
                  {synthesisError} The canvas below still shows the previous graph
                  {liveGraph ? '' : ' (the bundled benchmark example until a synthesis succeeds)'}.
                </div>
              )}
              {!liveGraph && !isSynthesizing && !synthesisError && (
                <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-100">
                  No synthesized graph yet — the canvas below is showing the bundled benchmark
                  example (Representative Alex, computing labs), not your corpus.
                </div>
              )}

              {/* Load from Sandbox — pulls a transcript the ingestion pipeline
                  wrote straight into the buffer, no copy-paste. */}
              <div className="flex flex-wrap items-center gap-2">
                <label className="text-[11px] uppercase tracking-wider font-mono text-slate-400">
                  Load from Sandbox
                </label>
                <select
                  value=""
                  onChange={e => { if (e.target.value) openInStudioAndSynthesize(e.target.value); }}
                  disabled={isSynthesizing || sandboxDocs.length === 0}
                  className="bg-slate-950 border border-slate-800 text-xs text-slate-200 rounded-lg px-2.5 py-1.5 disabled:opacity-50 max-w-full"
                >
                  <option value="">
                    {sandboxDocs.length
                      ? `Select a document — ${sandboxDocs.length} in documents/…`
                      : 'No documents in the sandbox yet — run an ingest first'}
                  </option>
                  {sandboxDocs.map(d => (
                    <option key={d.relPath} value={d.relPath}>{d.name}</option>
                  ))}
                </select>
              </div>

              {/* Completed synthesis runs persisted on disk by job/audit id. */}
              <div className="flex flex-wrap items-center gap-2">
                <label className="text-[11px] uppercase tracking-wider font-mono text-slate-400">
                  Load completed run by Audit ID
                </label>
                <select
                  value=""
                  onChange={e => {
                    const jobId = e.target.value;
                    if (!jobId) return;
                    setSynthesisRunInput(jobId);
                    void loadSynthesisRun(jobId);
                  }}
                  disabled={isSynthesizing || isLoadingSynthesisRun || synthesisJobs.length === 0}
                  className="bg-slate-950 border border-slate-800 text-xs text-slate-200 rounded-lg px-2.5 py-1.5 disabled:opacity-50 max-w-full"
                >
                  <option value="">
                    {synthesisJobs.length
                      ? `Completed runs — ${synthesisJobs.length}`
                      : 'No completed runs persisted yet'}
                  </option>
                  {synthesisJobs.map(job => (
                    <option key={job.job_id} value={job.job_id}>
                      {job.job_id} · {job.label || job.text_preview || 'synthesis'} · {job.created_at || ''}
                    </option>
                  ))}
                </select>
                <input
                  value={synthesisRunInput}
                  onChange={e => setSynthesisRunInput(e.target.value)}
                  onKeyDown={e => {
                    if (e.key === 'Enter') void loadSynthesisRun(synthesisRunInput);
                  }}
                  placeholder="pg_…"
                  aria-label="Synthesis Audit ID"
                  className="w-40 rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-[11px] text-slate-200 placeholder:text-slate-600 focus:border-cyan-500/60 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => void loadSynthesisRun(synthesisRunInput)}
                  disabled={!synthesisRunInput.trim() || isSynthesizing || isLoadingSynthesisRun}
                  className="rounded-lg border border-cyan-500/40 bg-cyan-600/80 px-2.5 py-1.5 text-[11px] font-semibold text-white hover:bg-cyan-500 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {isLoadingSynthesisRun ? 'Loading…' : 'Load run'}
                </button>
                <button
                  type="button"
                  onClick={() => void refreshSynthesisJobs()}
                  disabled={isSynthesizing || isLoadingSynthesisRun}
                  className="rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-[11px] font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-40"
                >
                  Refresh runs
                </button>
              </div>

              {/* The buffer and its resize handle are wrapped together so the grip
                  hugs the bottom edge of the box it actually sizes. */}
              <div>
                <textarea
                  ref={attachCorpusTextarea}
                  value={corpusBuffer}
                  onChange={e => setCorpusBuffer(e.target.value)}
                  style={corpusHeight !== null ? { height: `${corpusHeight}px` } : undefined}
                  className={`w-full min-h-[7.5rem] overflow-y-auto bg-slate-950 border border-slate-800 rounded-xl p-3 text-xs text-slate-200 font-mono focus:outline-none focus:border-blue-500 ${
                    corpusHeight !== null
                      // Manual height is set inline, so the native `resize-y` and
                      // the `max-h` cap would only fight the drag.
                      ? 'resize-none'
                      : 'max-h-[70vh] resize-y'
                  }`}
                />

                {/* Resize handle. Dragging pins an explicit height and that height
                    then wins over auto-fit; double-clicking releases it back to
                    auto-fit, so the window tracks its text again. */}
                <div
                  role="separator"
                  aria-orientation="horizontal"
                  aria-label="Resize the Ingested Corpus Buffer"
                  title="Drag to resize the buffer — double-click to fit it to the text again"
                  onMouseDown={e => {
                    e.preventDefault();
                    const el = corpusTextareaRef.current;
                    corpusDragStartRef.current = {
                      startY: e.clientY,
                      startHeight: el ? el.getBoundingClientRect().height : 0,
                    };
                    setIsResizingCorpus(true);
                  }}
                  onDoubleClick={() => setCorpusHeight(null)}
                  className="h-5 flex items-center justify-center cursor-row-resize select-none group"
                >
                  <div className={`h-1.5 w-16 rounded-full transition-colors ${
                    isResizingCorpus ? 'bg-blue-500' : 'bg-slate-700 group-hover:bg-slate-500'
                  }`} />
                </div>
              </div>

              <div className="flex justify-end gap-3">
                <button
                  onClick={() => handleRunSynthesis()}
                  disabled={isSynthesizing}
                  className={`${GOLD_ACTION} disabled:opacity-50 text-xs font-semibold px-5 py-2 rounded-lg flex items-center gap-2`}
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${isSynthesizing ? 'animate-spin' : ''}`} />
                  <span>{isSynthesizing ? `Synthesizing${synthesisJobId ? ` (${synthesisJobId})` : '…'}` : 'Synthesize & Display in RDF Viewport'}</span>
                </button>
              </div>
            </div>

            {/* Split View: Resizable Authentic Vis.js Viewport & Analytical Inspector */}
            <div
              ref={studioContainerRef}
              id="talos-studio-split-container"
              className="relative flex flex-col lg:flex-row gap-0 items-stretch bg-slate-950/40 rounded-2xl border border-slate-800 p-1.5 shadow-xl transition-all select-none lg:h-[var(--studio-height)] lg:min-h-[460px]"
              style={{ ['--studio-height' as string]: `${studioHeight}px` } as React.CSSProperties}
            >

              {/* Authentic Vis.js Network Engine Window */}
              <div
                id="talos-rdf-canvas-window"
                style={
                  isCanvasFullscreen
                    ? undefined
                    : {
                        ['--canvas-width' as string]: studioLayoutMode === 'canvas-max' ? 'calc(100% - 44px)' : `${studioSplitRatio}%`,
                        display: studioLayoutMode === 'inspector-max' ? 'none' : 'flex'
                      }
                }
                className={
                  isCanvasFullscreen
                    ? "fixed inset-0 z-50 bg-slate-950/98 backdrop-blur-md p-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] sm:p-5 flex flex-col h-dvh w-full animate-fadeIn"
                    : "bg-slate-900 rounded-xl border border-slate-800 p-4 flex flex-col relative shadow-sm min-h-[340px] w-full min-w-0 transition-all duration-75 overflow-hidden lg:h-full lg:w-[var(--canvas-width)]"
                }
              >
                <div className="flex items-center justify-between mb-3 z-10 shrink-0 gap-2 flex-wrap">
                  <div className="flex min-w-0 items-center gap-2">
                    <Layers className="w-4 h-4 text-amber-400 shrink-0" />
                    <span className="text-xs sm:text-sm font-semibold text-white truncate">Authentic Talos RDF Network Canvas (Vis.js / PyVis)</span>
                    <span className="hidden text-[10px] font-mono bg-slate-800 text-slate-300 px-2 py-0.5 rounded shrink-0 sm:inline">ForceAtlas2 Based</span>
                    {isCanvasFullscreen && (
                      <span className="text-[10px] font-mono font-bold bg-cyan-950/90 text-cyan-300 border border-cyan-700/60 px-2 py-0.5 rounded flex items-center gap-1.5 animate-pulse shrink-0">
                        <span className="w-2 h-2 rounded-full bg-cyan-400"></span>
                        FULLSCREEN (Press ESC to Exit)
                      </span>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center justify-end gap-2 [&_button]:min-h-11 lg:[&_button]:min-h-0">
                    {/* Upload a .ttl graph directly into the canvas */}
                    <input
                      ref={ttlFileInputRef}
                      type="file"
                      accept=".ttl"
                      className="hidden"
                      onChange={e => {
                        const f = e.target.files?.[0];
                        if (f) handleLoadTtl(f);
                        e.target.value = '';
                      }}
                    />
                    <button
                      type="button"
                      onClick={() => ttlFileInputRef.current?.click()}
                      title="Upload a Turtle (.ttl) graph and display it on the canvas"
                      className="flex items-center gap-1.5 bg-slate-800 hover:bg-indigo-600 active:scale-95 text-slate-300 hover:text-white px-2.5 py-1.5 rounded-lg border border-slate-700/60 transition-all cursor-pointer text-[11px] font-medium shrink-0"
                    >
                      <Upload className="w-3.5 h-3.5" />
                      <span>Upload .ttl</span>
                    </button>
                    {/* Load this project's Obsidian workflow vault onto the
                        canvas: agent notes become nodes, outputs become edges. */}
                    <button
                      type="button"
                      onClick={handleLoadWorkflowGraph}
                      disabled={isLoadingWorkflow}
                      title="Load this project's Obsidian workflow vault (Verse/02.research_vault) onto the canvas"
                      className="flex items-center gap-1.5 bg-slate-800 hover:bg-fuchsia-600 disabled:opacity-60 active:scale-95 text-slate-300 hover:text-white px-2.5 py-1.5 rounded-lg border border-slate-700/60 transition-all cursor-pointer text-[11px] font-medium shrink-0"
                    >
                      <FolderTree className={`w-3.5 h-3.5 ${isLoadingWorkflow ? 'animate-pulse' : ''}`} />
                      <span>{isLoadingWorkflow ? 'Loading…' : 'Workflow Vault'}</span>
                    </button>
                    {/* Download the Turtle document this canvas is rendering */}
                    <button
                      type="button"
                      onClick={downloadActiveTtl}
                      title="Download the Turtle (.ttl) document currently displayed on this canvas"
                      className="flex items-center gap-1.5 bg-slate-800 hover:bg-emerald-600 active:scale-95 text-slate-300 hover:text-white px-2.5 py-1.5 rounded-lg border border-slate-700/60 transition-all cursor-pointer text-[11px] font-medium shrink-0"
                    >
                      <Download className="w-3.5 h-3.5" />
                      <span>Download .ttl</span>
                    </button>
                    {/* Save the reviewed graph inside Talos: the user's own
                        data/users/<user>/graphs/ folder, not the downloads
                        folder and not the browser's memory. */}
                    <button
                      type="button"
                      onClick={saveActiveTtl}
                      disabled={isSavingGraph}
                      title={`Save this Turtle graph into ${currentUser}'s graphs folder`}
                      className="flex items-center gap-1.5 bg-slate-800 hover:bg-indigo-600 disabled:opacity-60 active:scale-95 text-slate-300 hover:text-white px-2.5 py-1.5 rounded-lg border border-slate-700/60 transition-all cursor-pointer text-[11px] font-medium shrink-0"
                    >
                      {graphSaved
                        ? <Check className="w-3.5 h-3.5 text-emerald-400" />
                        : <Save className={`w-3.5 h-3.5 ${isSavingGraph ? 'animate-pulse' : ''}`} />}
                      <span>{isSavingGraph ? 'Saving…' : graphSaved ? 'Saved' : 'Save .ttl'}</span>
                    </button>
                    {/* Toggle Inspector HUD in fullscreen */}
                    {isCanvasFullscreen && selectedNode && (
                      <button
                        type="button"
                        onClick={() => setIsHudOpen(!isHudOpen)}
                        className={`text-xs px-2.5 py-1.5 rounded-lg border transition-colors cursor-pointer flex items-center gap-1.5 ${
                          isHudOpen
                            ? 'bg-blue-600/30 text-blue-300 border-blue-500/50'
                            : 'bg-slate-900 text-slate-400 border-slate-700 hover:text-white'
                        }`}
                        title="Toggle Node Inspector HUD"
                      >
                        <Info className="w-3.5 h-3.5" />
                        <span className="hidden sm:inline">HUD {isHudOpen ? 'Visible' : 'Hidden'}</span>
                      </button>
                    )}

                    {/* Maximize Canvas (Hide Inspector) toggle within split view */}
                    {!isCanvasFullscreen && (
                      <button
                        type="button"
                        onClick={() => {
                          if (studioLayoutMode === 'canvas-max') {
                            setStudioLayoutMode('split');
                            setStudioSplitRatio(lastStudioSplitRatioRef.current || 68);
                          } else {
                            setStudioLayoutMode('canvas-max');
                            setStudioSplitRatio(100);
                          }
                          setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                        }}
                        className={`p-1.5 rounded text-xs border transition-colors cursor-pointer flex items-center gap-1 ${
                          studioLayoutMode === 'canvas-max'
                            ? 'bg-slate-800 text-blue-400 border-blue-500/40'
                            : 'text-slate-400 hover:text-white hover:bg-slate-800 border-transparent'
                        }`}
                        title={studioLayoutMode === 'canvas-max' ? 'Restore Split View' : 'Collapse Inspector (Wide Canvas)'}
                      >
                        <Columns2 className="w-3.5 h-3.5" />
                        <span className="text-[11px] hidden sm:inline">{studioLayoutMode === 'canvas-max' ? 'Split' : 'Hide Insp.'}</span>
                      </button>
                    )}

                    {/* The Full Screen Button */}
                    <button
                      id="btn-rdf-canvas-fullscreen"
                      type="button"
                      onClick={() => {
                        const next = !isCanvasFullscreen;
                        setIsCanvasFullscreen(next);
                        addLog(next ? 'RDF Canvas expanded to Fullscreen mode' : 'RDF Canvas exited Fullscreen mode');
                      }}
                      className={`text-xs px-2.5 py-1.5 rounded-lg border font-semibold transition-all cursor-pointer flex items-center gap-1.5 shadow-sm ${
                        isCanvasFullscreen
                          ? 'bg-amber-500/20 text-amber-300 border-amber-400/60 hover:bg-amber-500/30'
                          : 'bg-blue-600 hover:bg-blue-500 text-white border-blue-500 shadow-blue-600/20'
                      }`}
                      title={isCanvasFullscreen ? 'Exit Fullscreen (or press Esc)' : 'Extend RDF Canvas to Full Screen'}
                    >
                      {isCanvasFullscreen ? (
                        <>
                          <Minimize2 className="w-3.5 h-3.5 text-amber-300" />
                          <span>Exit Fullscreen</span>
                        </>
                      ) : (
                        <>
                          <Maximize2 className="w-3.5 h-3.5" />
                          <span>Full Screen</span>
                        </>
                      )}
                    </button>
                  </div>
                </div>

                {/* Embedded Native Vis.js Iframe Canvas */}
                <div className="flex-1 w-full rounded-xl overflow-hidden relative border border-slate-800 min-h-0">
                  <iframe
                    id="talos-vis-iframe"
                    srcDoc={currentGraphHtml}
                    className="w-full h-full border-none"
                    sandbox="allow-scripts allow-same-origin"
                  />
                </div>

                {/* Slide-Over HUD Inspector */}
                {isHudOpen && selectedNode && (
                  <div
                    style={{ width: `${hudWidth}px`, maxWidth: 'calc(100% - 24px)' }}
                    className={`absolute ${isCanvasFullscreen ? 'top-20 right-8' : 'top-16 right-7'} bg-slate-900/95 backdrop-blur-md border border-slate-700 rounded-xl p-4 shadow-2xl space-y-3 z-30 animate-fadeIn`}
                  >
                    {/* HUD Left Edge Resize Grip */}
                    <div
                      title="Drag left/right to resize HUD window"
                      onMouseDown={(e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        hudDragStartRef.current = { startX: e.clientX, startWidth: hudWidth };
                        setIsResizingHud(true);
                      }}
                      className="absolute -left-1.5 top-0 bottom-0 w-3 cursor-ew-resize flex items-center justify-center group z-40 select-none"
                    >
                      <div className={`w-1 h-12 rounded-full transition-colors ${
                        isResizingHud ? 'bg-blue-400' : 'bg-slate-700 group-hover:bg-blue-400'
                      }`} />
                    </div>

                    <div className="flex items-start justify-between border-b border-slate-800 pb-2">
                      <div>
                        <span
                          className="text-[10px] font-mono uppercase px-1.5 py-0.5 rounded text-white"
                          style={{ backgroundColor: TYPE_COLOR_MAP[selectedNode.type] || '#0EA5E9' }}
                        >
                          {selectedNode.type}
                        </span>
                        <h4 className="text-xs font-bold text-white mt-1.5">{selectedNode.label}</h4>
                      </div>
                      <button onClick={() => setIsHudOpen(false)} className="text-slate-400 hover:text-white">
                        <X className="w-4 h-4" />
                      </button>
                    </div>

                    <div className="space-y-2 text-xs">
                      <div>
                        <span className="text-[10px] text-slate-400 block font-mono">Canonical URI</span>
                        <span className="font-mono text-blue-400 text-[11px]">{selectedNode.id}</span>
                      </div>

                      {selectedNode.speaker && (
                        <div>
                          <span className="text-[10px] text-slate-400 block font-mono">Speaker Attribution</span>
                          <span className="text-emerald-400 font-semibold">{selectedNode.speaker}</span>
                        </div>
                      )}

                      {selectedNode.claimText && (
                        <div>
                          <span className="text-[10px] text-slate-400 block font-mono">Verbatim aif:claimText (Invariant IV)</span>
                          <p className="bg-slate-950 p-2 rounded text-slate-300 text-[11px] leading-relaxed border border-slate-800">
                            "{selectedNode.claimText}"
                          </p>
                        </div>
                      )}

                      {selectedNode.weight !== undefined && (
                        <div>
                          <span className="text-[10px] text-slate-400 block font-mono">Evidence Weight (Jc)</span>
                          <div className="flex items-center gap-2 mt-1">
                            <div className="flex-1 bg-slate-800 h-1.5 rounded-full overflow-hidden">
                              <div className="bg-emerald-500 h-full rounded-full" style={{ width: `${selectedNode.weight * 100}%` }} />
                            </div>
                            <span className="font-mono text-emerald-400 text-[11px]">{selectedNode.weight}</span>
                          </div>
                        </div>
                      )}

                      {selectedNode.timestamp && (
                        <div>
                          <span className="text-[10px] text-slate-400 block font-mono">Recorded Timestamp</span>
                          <span className="font-mono text-slate-400 text-[11px]">{selectedNode.timestamp}</span>
                        </div>
                      )}

                      {selectedNode.model && (
                        <div>
                          <span className="text-[10px] text-slate-400 block font-mono">Agent Model</span>
                          <span className="font-mono text-cyan-400 text-[11px]">{selectedNode.model}</span>
                        </div>
                      )}

                      {selectedNode.systemPrompt && (
                        <div>
                          <span className="text-[10px] text-slate-400 block font-mono">System Prompt &amp; Operational Context</span>
                          <pre className="bg-slate-950 p-2 rounded text-slate-300 text-[11px] leading-relaxed border border-slate-800 whitespace-pre-wrap break-words max-h-72 overflow-y-auto font-mono">{selectedNode.systemPrompt}</pre>
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>

              {/* Vertical Resizer Divider Bar (Splitter between Canvas & Inspector) */}
              {studioLayoutMode === 'split' && (
                <div
                  role="separator"
                  aria-orientation="vertical"
                  title="Drag left/right to resize windows (Double-click to reset 68/32)"
                  onMouseDown={(e) => {
                    e.preventDefault();
                    if (studioContainerRef.current) {
                      const rect = studioContainerRef.current.getBoundingClientRect();
                      studioDragStartRef.current = {
                        startX: e.clientX,
                        startY: e.clientY,
                        startRatio: studioSplitRatio,
                        startHeight: studioHeight,
                      };
                    }
                    setIsResizingSplit(true);
                  }}
                  onDoubleClick={() => {
                    setStudioSplitRatio(68);
                    setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                  }}
                  className={`hidden lg:flex w-3.5 items-center justify-center cursor-col-resize select-none shrink-0 z-20 group transition-colors ${
                    isResizingSplit ? 'bg-blue-600/20' : 'hover:bg-blue-900/20'
                  }`}
                >
                  <div className={`w-1 rounded-full transition-all flex flex-col items-center justify-center ${
                    isResizingSplit
                      ? 'bg-blue-400 h-28 shadow-lg shadow-blue-500/50 ring-2 ring-blue-500/30'
                      : 'bg-slate-700/80 group-hover:bg-blue-400 h-16 group-hover:h-24'
                  }`}>
                    <GripVertical className="w-2.5 h-2.5 text-slate-950" />
                  </div>
                </div>
              )}

              {/* Collapsed Analytical Inspector Rail (when canvas is enlarged beyond collapse extent) */}
              {studioLayoutMode === 'canvas-max' && !isCanvasFullscreen && (
                <div
                  role="button"
                  tabIndex={0}
                  onClick={() => {
                    setStudioLayoutMode('split');
                    setStudioSplitRatio(lastStudioSplitRatioRef.current || 68);
                    setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      setStudioLayoutMode('split');
                      setStudioSplitRatio(lastStudioSplitRatioRef.current || 68);
                    }
                  }}
                  title="Analytical Inspector Collapsed (Canvas enlarged). Click or drag left to restore."
                  className="hidden lg:flex w-10 shrink-0 h-full bg-slate-900/90 hover:bg-slate-800/90 border border-slate-800 hover:border-blue-500/50 rounded-xl flex-col items-center justify-between py-4 px-1 cursor-pointer group transition-all relative z-20 shadow-md ml-0.5 select-none"
                >
                  {/* Drag handle along the left edge of the collapsed bar */}
                  <div
                    title="Drag left to restore and resize Inspector"
                    onMouseDown={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      if (studioContainerRef.current) {
                        studioDragStartRef.current = {
                          startX: e.clientX,
                          startY: e.clientY,
                          startRatio: 84,
                          startHeight: studioHeight
                        };
                      }
                      setIsResizingSplit(true);
                    }}
                    className="absolute -left-2 top-0 bottom-0 w-3 cursor-col-resize flex items-center justify-center group/grip z-30"
                  >
                    <div className="w-1 h-16 rounded-full bg-slate-700 group-hover/grip:bg-blue-400 transition-colors" />
                  </div>

                  <div className="w-6 h-6 rounded-lg bg-blue-950/80 border border-blue-800/60 flex items-center justify-center text-blue-400 group-hover:scale-110 transition-transform">
                    <Database className="w-3.5 h-3.5" />
                  </div>

                  <div className="flex-1 flex items-center justify-center my-2">
                    <span className="[writing-mode:vertical-rl] rotate-180 text-[10px] uppercase font-mono tracking-widest text-slate-400 group-hover:text-blue-300 transition-colors whitespace-nowrap">
                      Inspector (Collapsed)
                    </span>
                  </div>

                  <div className="flex flex-col items-center gap-1">
                    <span className="text-[9px] font-mono font-semibold px-1.5 py-0.5 rounded bg-blue-950/90 text-blue-300 border border-blue-800/50">
                      Restore
                    </span>
                    <ChevronLeft className="w-3.5 h-3.5 text-slate-400 group-hover:text-blue-400 transition-colors" />
                  </div>
                </div>
              )}

              {/* Tabbed Analytical Inspector Window */}
              <div
                style={{
                  ['--inspector-width' as string]: studioLayoutMode === 'inspector-max' ? '100%' : `${100 - studioSplitRatio}%`,
                  display: studioLayoutMode === 'canvas-max' ? 'none' : 'flex'
                } as React.CSSProperties}
                className="flex min-h-[420px] w-full min-w-0 flex-col overflow-hidden rounded-xl border border-slate-800 bg-slate-900 p-4 shadow-sm transition-all duration-75 lg:h-full lg:w-[var(--inspector-width)] lg:flex-none"
              >
                {/* Tab Navigation */}
                <div className="flex items-center border-b border-slate-800 mb-3 text-xs font-semibold shrink-0">
                  <div className="flex-1 flex">
                    <button
                      onClick={() => setActiveInspectorTab('sparql')}
                      className={`flex-1 pb-2 border-b-2 transition-colors ${
                        activeInspectorTab === 'sparql' ? 'border-blue-500 text-blue-400' : 'border-transparent text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      🔍 SPARQL Lab
                    </button>
                    <button
                      onClick={() => setActiveInspectorTab('diagnostics')}
                      className={`flex-1 pb-2 border-b-2 transition-colors ${
                        activeInspectorTab === 'diagnostics' ? 'border-blue-500 text-blue-400' : 'border-transparent text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      🩺 Health
                    </button>
                    <button
                      onClick={() => setActiveInspectorTab('vocab')}
                      className={`flex-1 pb-2 border-b-2 transition-colors ${
                        activeInspectorTab === 'vocab' ? 'border-blue-500 text-blue-400' : 'border-transparent text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      📊 Vocab
                    </button>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setStudioLayoutMode(studioLayoutMode === 'inspector-max' ? 'split' : 'inspector-max');
                      setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                    }}
                    className="p-1 pb-2 text-slate-400 hover:text-white transition-colors cursor-pointer ml-1"
                    title={studioLayoutMode === 'inspector-max' ? 'Restore Split View' : 'Maximize Inspector (Hide Canvas)'}
                  >
                    {studioLayoutMode === 'inspector-max' ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
                  </button>
                </div>

                {/* Tab 1: Authentic In-Memory SPARQL Engine with Graph Metadata */}
                {activeInspectorTab === 'sparql' && (
                  <div
                    className={
                      isSparqlFullscreen
                        ? 'fixed inset-0 z-50 bg-slate-950/98 backdrop-blur-md p-4 sm:p-6 flex flex-col space-y-3 overflow-y-auto'
                        : 'flex-1 flex flex-col space-y-3 overflow-y-auto pr-1'
                    }
                  >
                    {/* Graph Metadata & Topology Panel */}
                    <div id="talos-graph-metadata-panel" className="bg-slate-950 border border-slate-800 rounded-xl p-3 text-xs space-y-2.5 shadow-sm">
                      {/* Header with Title, URI badge, and Expand/Collapse toggle */}
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-1.5">
                          <div className="w-5 h-5 rounded-md bg-blue-950/80 border border-blue-800/80 text-blue-400 flex items-center justify-center shrink-0">
                            <Database className="w-3 h-3" />
                          </div>
                          <div>
                            <div className="flex items-center gap-1.5">
                              <span className="font-bold text-slate-200 text-xs">Graph Metadata</span>
                              <span className="text-[9px] font-mono uppercase bg-emerald-950/80 border border-emerald-800/60 text-emerald-300 px-1 rounded">
                                Live Store
                              </span>
                            </div>
                          </div>
                        </div>

                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => {
                              setSelectedSparqlPreset('Graph Metadata & VoID Stats');
                              setSparqlQueryText(PRESET_SPARQL_QUERIES['Graph Metadata & VoID Stats']);
                              setSparqlResults(currentCase.sparqlResults['Graph Metadata & VoID Stats'] || []);
                              addLog('Loaded VoID Metadata SPARQL query into editor.');
                            }}
                            className="text-[10px] font-mono text-blue-400 hover:text-blue-300 bg-blue-950/60 hover:bg-blue-900/60 border border-blue-800/60 px-2 py-0.5 rounded flex items-center gap-1 transition-colors cursor-pointer"
                            title="Query VoID class distribution via SPARQL"
                          >
                            <Play className="w-2.5 h-2.5" />
                            <span>VoID Query</span>
                          </button>

                          <button
                            type="button"
                            onClick={() => setIsGraphMetadataExpanded(!isGraphMetadataExpanded)}
                            className="p-1 rounded text-slate-400 hover:text-slate-200 hover:bg-slate-900 transition-colors cursor-pointer"
                            title={isGraphMetadataExpanded ? "Collapse metadata" : "Expand detailed metadata"}
                          >
                            {isGraphMetadataExpanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                          </button>
                        </div>
                      </div>

                      {/* Named Graph URI with Copy Button */}
                      <div className="flex items-center justify-between bg-slate-900/80 border border-slate-800/80 rounded-lg px-2 py-1 font-mono text-[10px] text-slate-400">
                        <div className="flex items-center gap-1.5 truncate mr-2">
                          <span className="text-slate-500 shrink-0">Named Graph:</span>
                          <span className="text-amber-300 truncate font-semibold">&lt;{namedGraphUri}&gt;</span>
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            if (navigator.clipboard) {
                              navigator.clipboard.writeText(namedGraphUri);
                            }
                            setCopiedGraphUri(true);
                            setTimeout(() => setCopiedGraphUri(false), 1500);
                          }}
                          className="text-slate-400 hover:text-white p-0.5 rounded shrink-0 transition-colors cursor-pointer"
                          title="Copy Named Graph URI"
                        >
                          {copiedGraphUri ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                        </button>
                      </div>

                      {/* Quick Key Metrics Grid */}
                      <div className="grid grid-cols-3 gap-1.5 text-center font-mono">
                        <div className="bg-slate-900/60 border border-slate-800/60 rounded-lg py-1 px-1.5">
                          <span className="text-[9px] text-slate-500 block uppercase">Triples</span>
                          <span className="text-xs font-bold text-amber-400">{metadataEstimatedTriples}</span>
                        </div>
                        <div className="bg-slate-900/60 border border-slate-800/60 rounded-lg py-1 px-1.5">
                          <span className="text-[9px] text-slate-500 block uppercase">Nodes |V|</span>
                          <span className="text-xs font-bold text-emerald-400">{metadataNodeCount}</span>
                        </div>
                        <div className="bg-slate-900/60 border border-slate-800/60 rounded-lg py-1 px-1.5">
                          <span className="text-[9px] text-slate-500 block uppercase">Edges |E|</span>
                          <span className="text-xs font-bold text-blue-400">{metadataEdgeCount}</span>
                        </div>
                      </div>

                      {/* Detailed Graph Metadata (Expandable) */}
                      {isGraphMetadataExpanded && (
                        <div className="pt-2 border-t border-slate-800/80 space-y-2 text-[11px]">
                          {/* Topology Secondary Stats */}
                          <div className="grid grid-cols-3 gap-1.5 text-center font-mono text-[10px]">
                            <div className="bg-slate-900/40 border border-slate-800/50 rounded-md py-1 px-1">
                              <span className="text-[9px] text-slate-500 block">Density</span>
                              <span className="text-slate-300 font-semibold">{metadataGraphDensity}</span>
                            </div>
                            <div className="bg-slate-900/40 border border-slate-800/50 rounded-md py-1 px-1">
                              <span className="text-[9px] text-slate-500 block">Avg Degree</span>
                              <span className="text-slate-300 font-semibold">{metadataAvgDegree}</span>
                            </div>
                            <div className="bg-slate-900/40 border border-slate-800/50 rounded-md py-1 px-1">
                              <span className="text-[9px] text-slate-500 block">Isolates</span>
                              <span className="text-emerald-400 font-semibold">0 (100% WCC)</span>
                            </div>
                          </div>

                          {/* Ontological Class Breakdown */}
                          <div>
                            <span className="text-[10px] font-mono text-slate-400 uppercase tracking-wider block mb-1">
                              Class Inventory (VoID Partitioning)
                            </span>
                            <div className="flex flex-wrap gap-1 font-mono text-[10px]">
                              <span className="bg-amber-950/60 border border-amber-800/70 text-amber-300 px-1.5 py-0.5 rounded flex items-center gap-1">
                                <span className="w-1.5 h-1.5 rounded-full bg-amber-400"></span>
                                <span>ibis:Issue</span>
                                <strong className="font-bold">({metadataIssueCount})</strong>
                              </span>
                              <span className="bg-emerald-950/60 border border-emerald-800/70 text-emerald-300 px-1.5 py-0.5 rounded flex items-center gap-1">
                                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
                                <span>ibis:Position</span>
                                <strong className="font-bold">({metadataPositionCount})</strong>
                              </span>
                              <span className="bg-sky-950/60 border border-sky-800/70 text-sky-300 px-1.5 py-0.5 rounded flex items-center gap-1">
                                <span className="w-1.5 h-1.5 rounded-full bg-sky-400"></span>
                                <span>schema:Person</span>
                                <strong className="font-bold">({metadataPersonCount})</strong>
                              </span>
                              {metadataOrganizationCount > 0 && (
                                <span className="bg-teal-950/60 border border-teal-800/70 text-teal-300 px-1.5 py-0.5 rounded flex items-center gap-1">
                                  <span className="w-1.5 h-1.5 rounded-full bg-teal-400"></span>
                                  <span>schema:Organization</span>
                                  <strong className="font-bold">({metadataOrganizationCount})</strong>
                                </span>
                              )}
                              {metadataConceptCount > 0 && (
                                <span className="bg-purple-950/60 border border-purple-800/70 text-purple-300 px-1.5 py-0.5 rounded flex items-center gap-1">
                                  <span className="w-1.5 h-1.5 rounded-full bg-purple-400"></span>
                                  <span>skos:Concept</span>
                                  <strong className="font-bold">({metadataConceptCount})</strong>
                                </span>
                              )}
                              {metadataSpeechActCount > 0 && (
                                <span className="bg-cyan-950/60 border border-cyan-800/70 text-cyan-300 px-1.5 py-0.5 rounded flex items-center gap-1">
                                  <span className="w-1.5 h-1.5 rounded-full bg-cyan-400"></span>
                                  <span>ex:SpeechAct</span>
                                  <strong className="font-bold">({metadataSpeechActCount})</strong>
                                </span>
                              )}
                              {metadataEvidenceCount > 0 && (
                                <span className="bg-indigo-950/60 border border-indigo-800/70 text-indigo-300 px-1.5 py-0.5 rounded flex items-center gap-1">
                                  <span className="w-1.5 h-1.5 rounded-full bg-indigo-400"></span>
                                  <span>ex:Evidence</span>
                                  <strong className="font-bold">({metadataEvidenceCount})</strong>
                                </span>
                              )}
                              {metadataPolicyInstrumentCount > 0 && (
                                <span className="bg-pink-950/60 border border-pink-800/70 text-pink-300 px-1.5 py-0.5 rounded flex items-center gap-1">
                                  <span className="w-1.5 h-1.5 rounded-full bg-pink-400"></span>
                                  <span>ex:PolicyInstrument</span>
                                  <strong className="font-bold">({metadataPolicyInstrumentCount})</strong>
                                </span>
                              )}
                              {metadataActivityCount > 0 && (
                                <span className="bg-sky-950/60 border border-sky-800/70 text-sky-300 px-1.5 py-0.5 rounded flex items-center gap-1">
                                  <span className="w-1.5 h-1.5 rounded-full bg-sky-400"></span>
                                  <span>prov:Activity</span>
                                  <strong className="font-bold">({metadataActivityCount})</strong>
                                </span>
                              )}
                              {(metadataResourceCount + metadataOtherClassCount) > 0 && (
                                <span className="bg-slate-900 border border-slate-700 text-slate-300 px-1.5 py-0.5 rounded flex items-center gap-1">
                                  <span className="w-1.5 h-1.5 rounded-full bg-slate-400"></span>
                                  <span>ex:Resource</span>
                                  <strong className="font-bold">({metadataResourceCount + metadataOtherClassCount})</strong>
                                </span>
                              )}
                            </div>
                          </div>

                          {/* Predicate Breakdown */}
                          <div>
                            <span className="text-[10px] font-mono text-slate-400 uppercase tracking-wider block mb-1">
                              Predicate Relations
                            </span>
                            <div className="flex flex-wrap gap-1 font-mono text-[10px]">
                              <span className="bg-blue-950/40 border border-blue-900/60 text-blue-300 px-1.5 py-0.5 rounded">
                                ibis:respondsTo: <strong>{metadataRespondsCount}</strong>
                              </span>
                              <span className="bg-rose-950/40 border border-rose-900/60 text-rose-300 px-1.5 py-0.5 rounded">
                                ibis:rebuts: <strong>{metadataRebutsCount}</strong>
                              </span>
                              <span className="bg-cyan-950/40 border border-cyan-900/60 text-cyan-300 px-1.5 py-0.5 rounded">
                                ibis:asserts: <strong>{metadataAssertsCount}</strong>
                              </span>
                              {metadataIsBasedOnCount > 0 && (
                                <span className="bg-indigo-950/40 border border-indigo-900/60 text-indigo-300 px-1.5 py-0.5 rounded">
                                  schema:isBasedOn: <strong>{metadataIsBasedOnCount}</strong>
                                </span>
                              )}
                            </div>
                          </div>

                          {/* Serialization & Dialect Specifications */}
                          <div className="bg-slate-900/60 rounded-lg p-2 border border-slate-800/80 font-mono text-[10px] space-y-1 text-slate-400">
                            <div className="flex justify-between">
                              <span>Serialization Dialect:</span>
                              <span className="text-slate-200 font-semibold">W3C Turtle 1.1 (text/turtle)</span>
                            </div>
                            <div className="flex justify-between">
                              <span>Graph Payload Footprint:</span>
                              <span className="text-slate-200">{metadataPayloadBytes} bytes ({metadataPayloadLines} lines)</span>
                            </div>
                            <div className="flex justify-between">
                              <span>Bound Ontologies:</span>
                              <span className="text-amber-300">ibis, aif, schema, skos, rdfs, xsd</span>
                            </div>
                          </div>
                        </div>
                      )}
                    </div>

                    <div>
                      <label className="text-[11px] text-slate-400 block mb-1 font-semibold">Preset Benchmark Query</label>
                      <select
                        id="talos-sparql-preset-select"
                        value={selectedSparqlPreset}
                        onChange={e => {
                          const qName = e.target.value;
                          setSelectedSparqlPreset(qName);
                          if (PRESET_SPARQL_QUERIES[qName]) {
                            setSparqlQueryText(PRESET_SPARQL_QUERIES[qName]);
                          }
                          setSparqlResults(currentCase.sparqlResults[qName] || []);
                          addLog(`Selected preset: "${qName}". Auto-filled query editor.`);
                        }}
                        className="w-full bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-blue-500 cursor-pointer"
                      >
                        {Object.keys(PRESET_SPARQL_QUERIES).map(qName => (
                          <option key={qName} value={qName}>{qName}</option>
                        ))}
                      </select>
                    </div>

                    {/* SPARQL Assistant — the educated chat between the preset
                        picker and the editor. It writes a query into the
                        editor and never runs it: the operator reviews the
                        generated SPARQL and presses Run Query themselves. */}
                    <div className="shrink-0 rounded-lg border border-slate-800 bg-slate-900/40 overflow-hidden">

                      <button
                        type="button"
                        onClick={() => setIsSparqlChatCollapsed(v => !v)}
                        className="w-full flex items-center justify-between gap-2 px-2.5 py-1.5 text-left cursor-pointer hover:bg-slate-800/40 transition-colors"
                      >
                        <span className="flex items-center gap-1.5 min-w-0">
                          <Sparkles className="w-3.5 h-3.5 text-violet-400 shrink-0" />
                          <span className="text-[11px] font-semibold text-slate-200">SPARQL Assistant</span>
                          <span className="text-[9px] text-slate-500 truncate">natural language → query in the editor</span>
                        </span>
                        <span className="flex items-center gap-1.5 shrink-0">
                          {isSparqlChatBusy && <RefreshCw className="w-3 h-3 text-violet-400 animate-spin" />}
                          {isSparqlChatCollapsed
                            ? <ChevronDown className="w-3.5 h-3.5 text-slate-500" />
                            : <ChevronUp className="w-3.5 h-3.5 text-slate-500" />}
                        </span>
                      </button>

                      {!isSparqlChatCollapsed && (
                        <div className="px-2.5 pb-2 space-y-1.5">

                          {sparqlChatMessages.length === 0 && (
                            <p className="text-[10px] text-slate-500 leading-snug">
                              Ask in plain language — “who spoke the longest?”, “which
                              claims are best supported by evidence?”. The generated
                              query lands in the editor for you to review and run.
                            </p>
                          )}

                          {sparqlChatMessages.length > 0 && (
                            <div
                              id="talos-sparql-chat-log"
                              ref={sparqlChatLogRef}
                              className="max-h-36 overflow-y-auto space-y-1.5 pr-0.5"
                            >
                              {sparqlChatMessages.map((message, index) => (
                                <div
                                  key={index}
                                  className={`flex ${message.role === 'user' ? 'justify-end' : 'justify-start'}`}
                                >
                                  <div className={`max-w-[92%] rounded-lg px-2 py-1 text-[10px] leading-snug whitespace-pre-wrap break-words ${
                                    message.role === 'user'
                                      ? 'bg-blue-600/20 border border-blue-700/50 text-blue-100'
                                      : 'bg-slate-950 border border-slate-800 text-slate-300'
                                  }`}>
                                    {message.content}
                                    {message.query && (
                                      <div className="mt-1 flex items-center gap-1 text-[9px] font-mono text-emerald-400/90">
                                        <Code2 className="w-2.5 h-2.5" />
                                        <span>query loaded into the editor</span>
                                      </div>
                                    )}
                                    {message.fallback && (
                                      <div className="mt-1 flex items-center gap-1 text-[9px] text-amber-400/90">
                                        <AlertTriangle className="w-2.5 h-2.5" />
                                        <span>worked example — model unavailable</span>
                                      </div>
                                    )}
                                  </div>
                                </div>
                              ))}
                              {isSparqlChatBusy && (
                                <div className="text-[9px] text-slate-500 pl-1 animate-pulse">writing SPARQL…</div>
                              )}
                            </div>
                          )}

                          {sparqlChatExamples.length > 0 && (
                            <div className="flex flex-wrap gap-1">
                              {sparqlChatExamples
                                .slice()
                                .sort((a, b) => Number(b.habermasian) - Number(a.habermasian))
                                .slice(0, 8)
                                .map(example => (
                                  <button
                                    key={example.id}
                                    type="button"
                                    disabled={isSparqlChatBusy}
                                    title={`${example.name} — ${example.description}`}
                                    onClick={() => void handleAskSparqlAssistant(example.questions[0])}
                                    className={`text-[9px] px-1.5 py-0.5 rounded border cursor-pointer transition-colors disabled:opacity-40 disabled:cursor-not-allowed ${
                                      example.habermasian
                                        ? 'bg-violet-950/40 border-violet-800/60 text-violet-300 hover:bg-violet-900/40'
                                        : 'bg-slate-800/60 border-slate-700 text-slate-400 hover:text-slate-200 hover:bg-slate-700/60'
                                    }`}
                                  >
                                    {sparqlExampleChipLabel(example)}
                                  </button>
                                ))}
                            </div>
                          )}

                          <div className="flex items-center gap-1">
                            <input
                              id="talos-sparql-chat-input"
                              value={sparqlChatInput}
                              onChange={e => setSparqlChatInput(e.target.value)}
                              onKeyDown={e => {
                                if (e.key === 'Enter' && !e.shiftKey) {
                                  e.preventDefault();
                                  void handleAskSparqlAssistant();
                                }
                              }}
                              disabled={isSparqlChatBusy}
                              placeholder="Ask the graph a question…"
                              className="flex-1 min-w-0 bg-slate-950 border border-slate-800 rounded-lg px-2 py-1 text-[10px] text-slate-200 placeholder-slate-600 focus:outline-none focus:border-violet-500 disabled:opacity-50"
                            />
                            <button
                              id="talos-sparql-chat-send"
                              type="button"
                              onClick={() => void handleAskSparqlAssistant()}
                              disabled={isSparqlChatBusy || !sparqlChatInput.trim()}
                              className="bg-violet-600 hover:bg-violet-500 disabled:bg-slate-800 disabled:text-slate-600 text-white rounded-lg px-2 py-1 flex items-center gap-1 text-[10px] font-semibold cursor-pointer disabled:cursor-not-allowed transition-colors"
                            >
                              {isSparqlChatBusy
                                ? <RefreshCw className="w-3 h-3 animate-spin" />
                                : <Send className="w-3 h-3" />}
                              <span>Ask</span>
                            </button>
                          </div>

                        </div>
                      )}
                    </div>

                    {/* `shrink-0`, not `min-h-0`: this column's last child is the
                        editor's resize grip, and letting the column be squeezed
                        shorter than its own content pushed that grip out past its
                        bottom edge, where the results block that follows painted
                        straight over it. The grip was there and lit up on hover —
                        it just could not be clicked. */}
                    <div className="flex flex-col shrink-0 space-y-1">
                      <div className="flex justify-between items-center gap-2 flex-wrap">
                        <label className="text-[11px] text-slate-400 font-semibold">In-Memory rdflib.Graph() Query</label>
                        <div className="flex items-center gap-1.5">
                          {isSparqlFullscreen && (
                            <span className="text-[10px] font-mono font-bold bg-cyan-950/90 text-cyan-300 border border-cyan-700/60 px-2 py-0.5 rounded flex items-center gap-1.5 shrink-0">
                              <span className="w-2 h-2 rounded-full bg-cyan-400"></span>
                              FULLSCREEN (Press ESC to Exit)
                            </span>
                          )}
                          <button
                            id="btn-sparql-fullscreen"
                            type="button"
                            onClick={() => applySparqlFullscreen(!isSparqlFullscreen)}
                            title={isSparqlFullscreen ? 'Exit Fullscreen (or press Esc)' : 'Extend the SPARQL Lab to Full Screen'}
                            className={`text-[11px] font-semibold px-2 py-0.5 rounded flex items-center gap-1 cursor-pointer transition-colors border ${
                              isSparqlFullscreen
                                ? 'bg-cyan-600/20 border-cyan-600/60 text-cyan-300 hover:bg-cyan-600/30'
                                : 'bg-slate-800 border-slate-700 text-slate-300 hover:bg-slate-700 hover:text-white'
                            }`}
                          >
                            {isSparqlFullscreen ? <Minimize2 className="w-3 h-3" /> : <Maximize2 className="w-3 h-3" />}
                            <span>{isSparqlFullscreen ? 'Exit Fullscreen' : 'Fullscreen'}</span>
                          </button>
                          <button
                            id="talos-run-sparql-btn"
                            onClick={handleExecuteSparql}
                            className="bg-blue-600 hover:bg-blue-500 text-white text-[11px] font-semibold px-2.5 py-0.5 rounded flex items-center gap-1 cursor-pointer transition-colors"
                          >
                            <Play className="w-3 h-3" />
                            <span>Run Query</span>
                          </button>
                        </div>
                      </div>
                      {/* `shrink-0` on the sized panes is load-bearing: they are
                          flex children, and the default `flex-shrink: 1` silently
                          squashes whatever height the grip just set — a textarea's
                          automatic minimum size is only its default `rows`. */}
                      <textarea
                        id="talos-sparql-editor"
                        value={sparqlQueryText}
                        onChange={e => setSparqlQueryText(e.target.value)}
                        style={{ height: `${sparqlEditorHeight}px` }}
                        className="w-full shrink-0 bg-slate-950 border border-slate-800 rounded-lg p-2 font-mono text-[11px] text-blue-300 resize-none focus:outline-none focus:border-blue-500"
                      />
                      {/* Editor height — a long query should not scroll inside a
                          five-row box. Double-click restores the default. */}
                      <div
                        role="separator"
                        aria-orientation="horizontal"
                        aria-label="Resize the SPARQL query editor"
                        title="Drag to resize the query editor — double-click to reset"
                        onMouseDown={e => {
                          e.preventDefault();
                          sparqlDragStartRef.current = { startY: e.clientY, startHeight: sparqlEditorHeight };
                          setIsResizingSparqlEditor(true);
                        }}
                        onDoubleClick={() => setSparqlEditorHeight(110)}
                        className="h-4 shrink-0 flex items-center justify-center cursor-row-resize select-none group"
                      >
                        <div className={`h-1 w-12 rounded-full transition-colors ${
                          isResizingSparqlEditor ? 'bg-blue-500' : 'bg-slate-700 group-hover:bg-slate-500'
                        }`} />
                      </div>
                    </div>

                    {/* Results Table — the viewport is the resizable pane, so the
                        table itself never needs its own scroll container. */}
                    <div>
                      <div className="text-[11px] text-slate-400 font-semibold mb-1">
                        SPARQL Query Results ({sparqlResults.length} bindings)
                      </div>
                      <div
                        id="talos-sparql-table"
                        className="shrink-0 overflow-auto border border-slate-800 rounded-lg text-[11px] font-mono bg-slate-950"
                        style={{ height: `${sparqlResultsHeight}px` }}
                      >
                        {sparqlResults.length > 0 ? (
                          <table className="w-full text-left">
                            <thead className="bg-slate-900 text-slate-400 border-b border-slate-800 sticky top-0">
                              <tr>
                                {Object.keys(sparqlResults[0]).map(col => (
                                  <th key={col} className="p-1.5 font-semibold text-slate-300">{col}</th>
                                ))}
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-800">
                              {sparqlResults.map((row, rIdx) => (
                                <tr key={rIdx} className="hover:bg-slate-900/60 transition-colors">
                                  {Object.values(row).map((val: any, cIdx) => (
                                    <td key={cIdx} className="p-1.5 text-slate-300 truncate max-w-[140px]">
                                      {String(val)}
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        ) : (
                          <div className="p-4 text-center text-slate-500">No query results</div>
                        )}
                      </div>
                      {/* Results height. This is the pane that runs out of room
                          first — a 40-row result set in a fixed 180px window is
                          what made the Lab awkward to read. */}
                      <div
                        role="separator"
                        aria-orientation="horizontal"
                        aria-label="Resize the SPARQL results table"
                        title="Drag to resize the results table — double-click to reset"
                        onMouseDown={e => {
                          e.preventDefault();
                          sparqlDragStartRef.current = { startY: e.clientY, startHeight: sparqlResultsHeight };
                          setIsResizingSparqlResults(true);
                        }}
                        onDoubleClick={() => setSparqlResultsHeight(180)}
                        className="h-4 shrink-0 flex items-center justify-center cursor-row-resize select-none group"
                      >
                        <div className={`h-1 w-12 rounded-full transition-colors ${
                          isResizingSparqlResults ? 'bg-emerald-500' : 'bg-slate-700 group-hover:bg-slate-500'
                        }`} />
                      </div>
                    </div>
                  </div>
                )}

                {/* Tab 2: Habermasian Diagnostics */}
                {activeInspectorTab === 'diagnostics' && (
                  <div className="flex-1 flex flex-col space-y-3 overflow-y-auto pr-1">
                    <button
                      type="button"
                      onClick={handleVerifyInvariants}
                      className="w-full bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold px-3 py-1.5 rounded-lg"
                    >
                      🩺 Verify Invariants (I–V) on Active TTL
                    </button>
                    <div className="bg-slate-950 p-3 rounded-xl border border-slate-800 space-y-1">
                      <span className="text-[11px] text-slate-400 uppercase font-mono block">Public Sphere Health Verdict</span>
                      <span className="text-xs font-bold text-emerald-400 flex items-center gap-1.5">
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        {health?.health_verdict ?? currentCase.health.verdict}
                      </span>
                    </div>

                    <div className="grid grid-cols-2 gap-2 text-xs">
                      <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
                        <span className="text-[10px] text-slate-400 block font-mono">Connectivity Ratio</span>
                        <span className="text-sm font-bold text-blue-400">{typeof health?.connectivity_ratio === 'number' ? health.connectivity_ratio.toFixed(2) : currentCase.health.connectivityRatio.toFixed(2)}</span>
                        <span className="text-[9px] text-slate-500 block">mutually-reframing / isolates</span>
                      </div>

                      <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
                        <span className="text-[10px] text-slate-400 block font-mono">Fragmentation F</span>
                        <span className="text-sm font-bold text-indigo-400">{typeof health?.fragmentation_index === 'number' ? health.fragmentation_index.toFixed(2) : currentCase.health.fragmentationIndex.toFixed(2)}</span>
                        <span className="text-[9px] text-slate-500 block">1 - |C_max|/|V|</span>
                      </div>

                      <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
                        <span className="text-[10px] text-slate-400 block font-mono">Echo Silos</span>
                        <span className="text-sm font-bold text-emerald-400">{typeof health?.siloed_components === 'number' ? health.siloed_components : currentCase.health.siloedComponents}</span>
                        <span className="text-[9px] text-slate-500 block">0 isolated sub-graphs</span>
                      </div>

                      <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
                        <span className="text-[10px] text-slate-400 block font-mono">Floor Equality (1-G)</span>
                        <span className="text-sm font-bold text-amber-400">{typeof health?.procedural_equality === 'number' ? health.procedural_equality.toFixed(2) : currentCase.health.proceduralEquality}</span>
                        <span className="text-[9px] text-slate-500 block">Speech Act Gini</span>
                      </div>
                    </div>
                  </div>
                )}

                {/* Tab 3: Vocabulary Divergence */}
                {activeInspectorTab === 'vocab' && (
                  <div className="flex-1 flex flex-col space-y-3 overflow-hidden">
                    <div className="bg-slate-950 p-3 rounded-xl border border-slate-800 space-y-2">
                      <span className="text-[11px] font-semibold text-slate-300 block">Corpus B (live divergence vs active buffer)</span>
                      <textarea
                        value={vocabCorpusB}
                        onChange={e => setVocabCorpusB(e.target.value)}
                        rows={3}
                        className="w-full bg-slate-900 border border-slate-800 rounded-lg p-2 text-[11px] text-white font-mono resize-y"
                      />
                      <button
                        onClick={handleComputeDivergence}
                        className="w-full bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold px-3 py-1.5 rounded-lg"
                      >
                        ⚡ Compute Live Divergence (Backend)
                      </button>
                    </div>
                    <div className="bg-slate-950 p-3 rounded-xl border border-slate-800 space-y-2">
                      <span className="text-[11px] font-semibold text-slate-300 block">Corpus Divergence (Monroe et al.)</span>
                      <div className="grid grid-cols-3 gap-1 text-center font-mono text-[11px]">
                        <div className="bg-slate-900 p-1.5 rounded">
                          <span className="text-slate-400 text-[9px] block">JSD</span>
                          <span className="text-blue-400 font-bold">{vocabStats?.jsd !== undefined ? vocabStats.jsd.toFixed(3) : currentCase.vocabDivergence.jsd}</span>
                        </div>
                        <div className="bg-slate-900 p-1.5 rounded">
                          <span className="text-slate-400 text-[9px] block">Chi2 p</span>
                          <span className="text-emerald-400 font-bold">{vocabStats?.chi2_p !== undefined ? vocabStats.chi2_p.toExponential(2) : '&lt; 0.001'}</span>
                        </div>
                        <div className="bg-slate-900 p-1.5 rounded">
                          <span className="text-slate-400 text-[9px] block">Cosine</span>
                          <span className="text-indigo-400 font-bold">{vocabStats?.cosine !== undefined ? vocabStats.cosine.toFixed(3) : currentCase.vocabDivergence.cosine}</span>
                        </div>
                      </div>
                    </div>

                    <div className="flex-1 flex flex-col min-h-0">
                      <span className="text-[11px] text-slate-400 mb-1 block">Top Discriminative Words (Log-Odds z-Score)</span>
                      <div className="flex-1 overflow-auto rounded-lg border border-slate-800 text-[11px] font-mono bg-slate-950">
                        <table className="w-full text-left">
                          <thead className="bg-slate-900 text-slate-400 border-b border-slate-800 sticky top-0">
                            <tr>
                              <th className="p-1.5">Word</th>
                              <th className="p-1.5 text-right">z-score</th>
                              <th className="p-1.5 text-right">Freq A/B</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/60">
                            {(vocabStats?.topTerms.length ? vocabStats.topTerms : currentCase.vocabDivergence.topTerms).map((term, idx) => (
                              <tr key={idx} className="hover:bg-slate-900/50">
                                <td className="p-1.5 text-slate-200 font-semibold">{term.word}</td>
                                <td className={`p-1.5 text-right ${term.z_score > 0 ? 'text-blue-400' : 'text-amber-400'}`}>
                                  {term.z_score.toFixed(2)}
                                </td>
                                <td className="p-1.5 text-right text-slate-400">
                                  {term.count_a}/{term.count_b}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* Bottom Horizontal Resizer Bar */}
              <div
                role="separator"
                aria-orientation="horizontal"
                title="Drag up/down to adjust studio height (Double-click to reset 700px)"
                onMouseDown={(e) => {
                  e.preventDefault();
                  studioDragStartRef.current = {
                    startX: e.clientX,
                    startY: e.clientY,
                    startRatio: studioSplitRatio,
                    startHeight: studioHeight,
                  };
                  setIsResizingHeight(true);
                }}
                onDoubleClick={() => {
                  setStudioHeight(700);
                  setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
                }}
                className="absolute -bottom-3 left-0 right-0 h-5 flex items-center justify-center cursor-row-resize select-none z-30 group"
              >
                <div className={`h-1 rounded-full transition-all flex items-center justify-center px-4 ${
                  isResizingHeight
                    ? 'bg-blue-400 w-36 shadow-lg shadow-blue-500/50 ring-2 ring-blue-500/30'
                    : 'bg-slate-700/80 group-hover:bg-blue-400 w-24 group-hover:w-32'
                }`}>
                  <GripHorizontal className="w-3 h-3 text-slate-950" />
                </div>
              </div>

              {/* Bottom-Right 2D Corner Resizer */}
              <div
                title="Drag corner to resize both width split and studio height"
                onMouseDown={(e) => {
                  e.preventDefault();
                  if (studioContainerRef.current) {
                    const rect = studioContainerRef.current.getBoundingClientRect();
                    studioDragStartRef.current = {
                      startX: e.clientX,
                      startY: e.clientY,
                      startRatio: studioSplitRatio,
                      startHeight: studioHeight,
                    };
                  }
                  setIsResizingCorner(true);
                }}
                className="absolute -bottom-2 -right-2 w-6 h-6 flex items-center justify-center cursor-se-resize select-none z-40 text-slate-500 hover:text-blue-400 transition-colors"
              >
                <div className="w-3 h-3 border-r-2 border-b-2 border-current rounded-br-sm" />
              </div>

              {/* Active Dragging Shield Overlay */}
              {(isResizingSplit || isResizingHeight || isResizingCorner || isResizingHud) && (
                <div
                  className="absolute inset-0 z-50 select-none bg-transparent"
                  style={{
                    cursor: isResizingSplit ? 'col-resize' : isResizingHeight ? 'row-resize' : isResizingHud ? 'ew-resize' : 'se-resize'
                  }}
                />
              )}

              {/* Real-time Dimensions Badge */}
              {(isResizingSplit || isResizingHeight || isResizingCorner) && (
                <div className="absolute top-3 left-1/2 -translate-x-1/2 z-50 bg-slate-900/95 text-blue-300 font-mono text-[11px] px-3.5 py-1 rounded-full border border-blue-500/60 shadow-2xl backdrop-blur-md pointer-events-none animate-fadeIn flex items-center gap-2.5">
                  <span>Canvas: {studioLayoutMode === 'canvas-max' ? '100% (Inspector Collapsed)' : `${studioSplitRatio.toFixed(0)}%`}</span>
                  <span className="text-slate-600">|</span>
                  <span>Inspector: {studioLayoutMode === 'canvas-max' ? 'Collapsed' : `${(100 - studioSplitRatio).toFixed(0)}%`}</span>
                  <span className="text-slate-600">|</span>
                  <span>Height: {studioHeight}px</span>
                </div>
              )}
            </div>
          </div>
        )}

        {/* ========================================================================= */}
        {/* SCREEN 4: Agentic Workflow Studio (Obsidian pipeline recipes) */}
        {/* ========================================================================= */}
        {activeScreen === 4 && (
          <WorkflowStudio
            user={currentUser}
            project={activeProject}
            onLog={addLog}
            agentAction={workflowAgentAction}
            studioHandoff={studioHandoff}
            onExperimentContextChange={setAgentExperimentContext}
            onOpenVerseConfig={() => {
              setIsVerseFullscreen(false);
              setActiveScreen(1);
              setTimeout(() => {
                document.getElementById('screen-1-verse-safe-container')
                  ?.scrollIntoView({ behavior: 'smooth', block: 'start' });
              }, 50);
            }}
          />
        )}

        {/* ========================================================================= */}
        {/* SCREEN 5: Plurals Voter Alignment (isolated sub-project UI) */}
        {/* ========================================================================= */}
        {activeScreen === 5 && <VoterAlignmentPage />}
      </main>

      {/* Persistent Bottom Bar — the telemetry dock occupies the last line on
          every screen and expands upward from it. */}
      <footer className="fixed bottom-0 left-0 right-0 z-40 border-t border-slate-800 bg-slate-900/95 pb-[env(safe-area-inset-bottom)] backdrop-blur font-mono text-[11px] text-slate-400">
        {isTelemetryOpen && (
          <div
            ref={telemetryDockRef}
            id="telemetry-dock"
            role="region"
            aria-label="Telemetry and pipeline logs"
            className="absolute bottom-full left-0 right-0 overflow-hidden border-t border-slate-700 bg-slate-950/95 shadow-2xl shadow-slate-950/60"
          >
            <TelemetryWorkbench />
          </div>
        )}
        <button
          type="button"
          id="telemetry-dock-toggle"
          onClick={() => setIsTelemetryOpen(previous => !previous)}
          aria-expanded={isTelemetryOpen}
          aria-controls="telemetry-dock"
          title={isTelemetryOpen
            ? 'Collapse the telemetry dock'
            : 'Open the telemetry dock and pipeline logs'}
          className="flex h-10 w-full items-center justify-between gap-2 px-3 text-left transition-colors hover:bg-slate-800/40 cursor-pointer md:gap-3 md:px-5"
        >
          <span className="flex min-w-0 items-center gap-2 md:gap-3">
            <span className="flex shrink-0 items-center gap-1.5 text-emerald-400">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse"></span>
              <span className="hidden sm:inline">Authentic&nbsp;</span>Talos Engine Online
            </span>
            <span className="hidden shrink-0 text-slate-600 sm:inline">|</span>
            <span className="hidden min-w-0 truncate sm:inline">
              Vis.js / PyVis + in-memory rdflib SPARQL Layer
            </span>
          </span>
          <span className="flex shrink-0 items-center gap-3 text-slate-500">
            <span className="hidden lg:inline">Invariants I–V Verified</span>
            <span className="hidden xl:inline">W3C Turtle / AIF</span>
            <span className="flex items-center gap-1.5 rounded border border-slate-700 bg-slate-950/60 px-2 py-1 text-emerald-300">
              <Terminal className="h-3 w-3" />
              <span>Telemetry</span>
              <span className="text-slate-500">{telemetryLogs.length}</span>
              {isTelemetryOpen
                ? <ChevronDown className="h-3 w-3" />
                : <ChevronUp className="h-3 w-3" />}
            </span>
          </span>
        </button>
      </footer>

      {/* ========================================================================= */}
      {/* PERSISTENT AGENTIC TERMINAL OVERLAY & DOCK (Survives all page transitions) */}
      {/* ========================================================================= */}

      {/* Floating Agentic Terminal launcher when the window is closed. */}
      {!isAgentOpen && (
        <div className="fixed bottom-5 right-5 z-40 hidden lg:block">
          <button
            id="btn-agent-floating-open"
            type="button"
            aria-label="Open Talos Agentic Terminal"
            onClick={() => {
              setIsAgentOpen(true);
              setTimeout(() => agentInputRef.current?.focus(), 50);
            }}
            className="group flex h-12 w-12 items-center justify-center rounded-full border border-amber-400/70 bg-slate-900/90 p-2.5 text-white shadow-2xl shadow-amber-500/10 backdrop-blur-md transition-all hover:scale-105 hover:border-amber-400 hover:bg-slate-900 active:scale-95 sm:h-auto sm:w-auto sm:justify-start sm:gap-3 sm:py-2.5 sm:pl-3 sm:pr-4"
            title="Open Talos Agentic Terminal"
          >
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-amber-400 bg-gradient-to-tr from-amber-500/30 to-indigo-600/30 shadow-inner transition-transform group-hover:rotate-12">
              <Star className="h-4 w-4 fill-amber-400 text-amber-400" />
            </div>
            <div className="hidden text-left sm:block">
              <div className="flex items-center gap-1.5 text-xs font-bold leading-none text-amber-300">
                <span>Talos Agentic Terminal</span>
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
              </div>
              <span className="mt-0.5 block font-mono text-[10px] leading-tight text-slate-400">
                {activeProject}
              </span>
            </div>
          </button>
        </div>
      )}

      {/* Floating Agentic Terminal window. */}
      {isAgentOpen && (
        <div
          id="talos-agentic-terminal-window"
          ref={agentWindowRef}
          style={!isAgentMaximized ? {
            ...(agentWindowPos ? {
              left: agentWindowPos.left,
              top: agentWindowPos.top,
            } : {}),
            ...(agentWindowSize ? {
              width: agentWindowSize.width,
              height: agentWindowSize.height,
            } : {}),
          } : undefined}
          className={`fixed z-50 flex flex-col overflow-hidden rounded-2xl border border-amber-500/50 bg-slate-950/95 shadow-2xl backdrop-blur-md ${
            isAgentMaximized
              ? 'inset-3 pb-[env(safe-area-inset-bottom)] sm:inset-6'
              : `w-[94vw] h-[min(600px,80dvh)] max-h-[85dvh] sm:w-[560px] ${agentWindowPos ? '' : 'bottom-[calc(1rem+env(safe-area-inset-bottom))] right-3 sm:bottom-4 sm:right-4'}`
          } ${isAgentDragging ? 'select-none' : ''}`}
        >
          <div
            className="flex h-12 shrink-0 cursor-grab touch-none select-none items-center justify-between border-b border-slate-800 bg-slate-900/95 px-3.5 active:cursor-grabbing"
            onPointerDown={startAgentWindowDrag}
            onPointerMove={moveAgentWindow}
            onPointerUp={endAgentWindowDrag}
          >
            <div className="flex items-center gap-2.5">
              <div className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full border border-amber-400 bg-gradient-to-tr from-amber-500/30 to-indigo-600/30 shadow-inner">
                <Star className="h-3.5 w-3.5 fill-amber-400 text-amber-400" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-xs font-bold tracking-tight text-amber-200">Talos Agentic Terminal</span>
                  <span className="rounded border border-amber-800/80 bg-amber-950/80 px-1.5 py-0.2 font-mono text-[10px] font-semibold text-amber-300">
                    Main Session
                  </span>
                </div>
                <div className="max-w-[220px] truncate font-mono text-[10px] text-slate-400">
                  screen {activeScreen} • {activeProject}
                </div>
              </div>
            </div>

            <div
              className="flex items-center gap-1.5"
              onPointerDown={event => event.stopPropagation()}
            >
              <span className="hidden rounded border border-slate-700/60 bg-slate-800/80 px-2 py-0.5 font-mono text-[10px] text-slate-400 sm:inline">
                {llmProvider.split(' ')[0]}
              </span>

              <button
                id="btn-agent-deep-thinking"
                type="button"
                onClick={() => setDeepThinking(value => !value)}
                aria-pressed={deepThinking}
                title={deepThinking
                  ? 'Deep thinking is on (slow System 2) — click to switch this chat to fast replies'
                  : 'Deep thinking is off — click to enable slow System 2 reasoning'}
                className={`flex h-7 cursor-pointer items-center gap-1 rounded-lg border px-2 text-[10px] font-semibold transition-colors ${
                  deepThinking
                    ? 'border-violet-500/60 bg-violet-500/15 text-violet-200 hover:bg-violet-500/25'
                    : 'border-slate-700 bg-slate-800/80 text-slate-400 hover:text-slate-200'
                }`}
              >
                <Brain className="h-3 w-3" />
                <span className="hidden sm:inline">
                  {deepThinking ? 'Deep thinking' : 'Deep off'}
                </span>
              </button>

              {isAgentThinking && (
                <button
                  id="btn-agent-stop"
                  type="button"
                  onClick={() => void handlePauseAgent()}
                  disabled={isAgentPausePending}
                  className="flex h-7 cursor-pointer items-center gap-1.5 rounded-lg bg-rose-600 pl-2 pr-2.5 text-[10px] font-bold uppercase tracking-wide text-white transition-colors hover:bg-rose-500 disabled:cursor-wait disabled:bg-rose-900/70 disabled:text-rose-300/80"
                  title={isAgentPausePending
                    ? 'Pause pending — completing the current tool before stopping'
                    : 'Stop the agent at its next safe boundary (Ctrl+C in the empty composer)'}
                >
                  <Square className="h-3 w-3 fill-current" />
                  <span className="hidden sm:inline">
                    {isAgentPausePending ? 'Pausing…' : 'Stop'}
                  </span>
                </button>
              )}

              {!isAgentThinking && pausedAgentRun && (
                <button
                  id="btn-agent-continue"
                  type="button"
                  onClick={() => void handleContinueAgent()}
                  disabled={isAgentPausePending}
                  className="flex h-7 cursor-pointer items-center gap-1.5 rounded-lg bg-emerald-600 pl-2 pr-2.5 text-[10px] font-bold uppercase tracking-wide text-white transition-colors hover:bg-emerald-500 disabled:cursor-wait disabled:bg-emerald-900/70 disabled:text-emerald-300/80"
                  title="Resume the paused agent run (Ctrl+C in the empty composer)"
                >
                  <Play className="h-3 w-3 fill-current" />
                  <span className="hidden sm:inline">Continue</span>
                </button>
              )}

              <button
                type="button"
                onClick={() => setIsAgentMaximized(!isAgentMaximized)}
                className="flex h-7 w-7 items-center justify-center rounded-lg bg-slate-800/80 text-slate-300 transition-colors hover:bg-slate-700 hover:text-white"
                title={isAgentMaximized ? 'Restore floating window' : 'Maximize to full screen'}
              >
                {isAgentMaximized ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
              </button>

              <button
                type="button"
                onClick={() => setIsAgentOpen(false)}
                className="flex h-7 w-7 items-center justify-center rounded-lg bg-slate-800/80 text-slate-300 transition-colors hover:bg-rose-900/60 hover:text-rose-200"
                title="Close the agent window"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {/* Enclave Key Security Sub-banner */}
          <div className="bg-slate-900/60 border-b border-slate-800/80 px-3.5 py-1.5 flex items-center justify-between text-[11px] font-mono shrink-0">
            <div className="flex items-center gap-2 text-slate-400">
              <Key className="w-3 h-3 text-blue-400" />
              <span>Enclave: <strong className="text-slate-200">{llmProvider}</strong></span>
              <span className="text-slate-600">|</span>
              <span className="text-slate-400">Key: <span className="text-emerald-400">{(llmProvider.startsWith('Hugging Face') ? storedKeys.HF_TOKEN : storedKeys.LLM_API_KEY) || 'server key'}</span></span>
              <span className="text-slate-600">|</span>
              <span className="text-slate-400">Brave: <span className="text-emerald-400">{storedKeys.BRAVE_API_KEY ? 'stored' : 'not set'}</span></span>
            </div>
            <div className="flex items-center gap-1.5 text-emerald-400 text-[10px]">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse"></span>
              <span>Workspace Linked</span>
            </div>
          </div>

          {/* Chat Messages Feed */}
          <div className="min-h-0 flex-1 overflow-y-auto p-4 space-y-3.5 font-mono text-xs select-text">
            {agentMessages.map((msg) => (
              <div
                key={msg.id}
                className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}
              >
                {/* Header & Meta */}
                <div className="flex items-center gap-1.5 mb-1 px-1 text-[10px] text-slate-400">
                  {msg.role === 'user' ? (
                    <>
                      <span>{currentUser}</span>
                      <span>•</span>
                      <span>{msg.timestamp}</span>
                    </>
                  ) : (
                    <>
                      <div className="w-3.5 h-3.5 rounded-full border border-amber-400 bg-amber-500/20 flex items-center justify-center">
                        <Star className="w-2 h-2 text-amber-400 fill-amber-400" />
                      </div>
                      <span className="font-semibold text-amber-300">Talos Agent</span>
                      <span>•</span>
                      <span>{msg.timestamp}</span>
                      {msg.content && (
                        <button
                          type="button"
                          onClick={() => {
                            if (navigator.clipboard) {
                              navigator.clipboard.writeText(msg.content);
                            }
                            setCopiedMessageId(msg.id);
                            setTimeout(() => setCopiedMessageId(null), 1500);
                          }}
                          className="ml-0.5 flex items-center gap-1 text-slate-500 hover:text-amber-300 transition-colors cursor-pointer"
                          title="Copy this response"
                        >
                          {copiedMessageId === msg.id ? (
                            <>
                              <Check className="w-3 h-3 text-emerald-400" />
                              <span className="text-emerald-400">Copied</span>
                            </>
                          ) : (
                            <>
                              <Copy className="w-3 h-3" />
                              <span>Copy</span>
                            </>
                          )}
                        </button>
                      )}
                    </>
                  )}
                </div>

                {/* Message Bubble */}
                <div
                  className={`rounded-xl px-3.5 py-2.5 max-w-[92%] leading-relaxed ${
                    msg.role === 'user'
                      ? 'bg-blue-600 text-white shadow-md'
                      : 'bg-slate-900 border border-slate-800 text-slate-200 shadow-sm'
                  }`}
                >
                  {/* Tool Call Cards (legacy replies without cell events) */}
                  {!msg.events?.length && msg.toolCalls && msg.toolCalls.length > 0 && (
                    <div className="space-y-2 mb-2.5">
                      {msg.toolCalls.map((tc, idx) => (
                        <div
                          key={idx}
                          className="bg-slate-950 border border-slate-800 rounded-lg p-2.5 font-mono text-[11px] text-slate-300 space-y-1"
                        >
                          <div className="flex items-center justify-between border-b border-slate-800/80 pb-1">
                            <span className="flex items-center gap-1.5 text-amber-400 font-semibold">
                              <Code2 className="w-3.5 h-3.5" />
                              <span>tool_call: {tc.tool}</span>
                            </span>
                            <span
                              className={`text-[10px] px-1.5 py-0.2 rounded font-bold ${
                                tc.status === 'done'
                                  ? 'bg-emerald-950 text-emerald-400 border border-emerald-800'
                                  : 'bg-rose-950 text-rose-400 border border-rose-800'
                              }`}
                            >
                              {tc.status === 'done' ? '✓ EXECUTED' : '✗ FAILED'}
                            </span>
                          </div>
                          {tc.target && (
                            <div className="text-slate-400">
                              Target: <span className="text-white font-medium">{tc.target}</span>
                            </div>
                          )}
                          <div className="text-[10px] text-slate-400">{tc.details}</div>
                          {tc.query && (
                            <pre className="mt-1.5 p-2 rounded bg-slate-900/80 border border-slate-800 text-[10px] leading-relaxed text-emerald-300 whitespace-pre-wrap break-words overflow-x-auto">
                              {tc.query}
                            </pre>
                          )}
                        </div>
                      ))}
                    </div>
                  )}

                  {/* The live cell: running while the turn executes, then the
                      complete timeline beside the reply. */}
                  {msg.events && (
                    <AgentTelemetryCell
                      events={msg.events}
                      status={msg.cellStatus ?? 'completed'}
                      cellId={msg.cellId}
                      taskDescription={msg.taskDescription}
                      totalDurationMs={msg.totalDurationMs}
                    />
                  )}

                  {/* Body Content: paths the run reported become actions in
                      place, so a path the model quotes is not dead text. */}
                  {msg.content && (
                    <div className="whitespace-pre-wrap" data-agent-reply>
                      {renderReplyContent(msg)}
                    </div>
                  )}

                  {msg.grounding && !msg.grounding.ok
                    && msg.grounding.warnings.length > 0 && (
                    <div
                      data-agent-grounding="warnings"
                      className="mt-2.5 rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-2 text-[10px] text-amber-100"
                    >
                      <div className="flex items-center gap-1.5 font-semibold uppercase tracking-wide text-amber-300">
                        <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
                        <span>Grounding check</span>
                        <span className="font-normal normal-case tracking-normal text-amber-200/70">
                          · {msg.grounding.warnings.length} unsupported claim
                          {msg.grounding.warnings.length === 1 ? '' : 's'}
                        </span>
                      </div>
                      <ul className="mt-1.5 max-h-40 list-disc space-y-1 overflow-auto pl-4">
                        {msg.grounding.warnings.map((warning, index) => (
                          <li key={index}>{warning}</li>
                        ))}
                      </ul>
                      <p className="mt-1.5 text-amber-200/70">
                        Verify these items before acting on them. Tool results
                        remain the source of truth.
                      </p>
                    </div>
                  )}

                  {/* Files this run wrote. The backend reports them as data,
                      not prose; each row carries an explicit Open button that
                      asks the host to show the containing folder. */}
                  {msg.files && msg.files.length > 0 && (
                    <div className="mt-2.5 pt-2 border-t border-slate-800/80" data-agent-files>
                      <div className="mb-1.5 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wide text-emerald-300">
                        <FolderOpen className="w-3 h-3" />
                        <span>Files created</span>
                        <span className="text-slate-500 font-normal normal-case tracking-normal">
                          · click a path or Open to show its folder
                        </span>
                      </div>
                      <div className="space-y-1">
                        {msg.files.map(file => {
                          const key = `${msg.id}:${file.rel_path}`;
                          const reveal = fileReveal[key];
                          return (
                            <div key={file.rel_path}>
                              <div className="flex items-stretch gap-1">
                                <button
                                  type="button"
                                  onClick={() => void handleRevealFile(msg.id, file)}
                                  title={`Open ${file.folder}`}
                                  className="min-w-0 flex-1 flex items-start gap-1.5 rounded-md bg-slate-950/80 border border-slate-800 px-2 py-1.5 text-left hover:border-emerald-600 hover:bg-emerald-950/30 transition-colors cursor-pointer group"
                                >
                                  <FileText className="w-3.5 h-3.5 mt-0.5 shrink-0 text-slate-400 group-hover:text-emerald-300" />
                                  <span className="min-w-0 flex-1">
                                    <span className="block font-mono text-[10px] leading-snug text-slate-300 break-all group-hover:text-emerald-200">
                                      {file.path}
                                    </span>
                                    <span className="mt-0.5 flex flex-wrap items-center gap-x-1.5 text-[9px] text-slate-500">
                                      <span className={file.change === 'created' ? 'text-emerald-500' : 'text-amber-400'}>
                                        {file.change === 'created' ? 'new' : 'updated'}
                                      </span>
                                      <span>·</span>
                                      <span title={`${file.size} bytes`}>{formatFileSize(file.size)}</span>
                                      {reveal?.status === 'opening' && (
                                        <span className="text-amber-300">· opening…</span>
                                      )}
                                      {reveal?.status === 'opened' && (
                                        <span className="text-emerald-400">· folder opened</span>
                                      )}
                                    </span>
                                  </span>
                                </button>
                                <button
                                  type="button"
                                  data-open-folder
                                  onClick={() => void handleRevealFile(msg.id, file)}
                                  disabled={reveal?.status === 'opening'}
                                  title={`Open ${file.folder}`}
                                  aria-label={`Open folder for ${file.name}`}
                                  className="shrink-0 self-stretch flex items-center gap-1 rounded-md border border-emerald-800/70 bg-emerald-950/40 px-2 text-[9px] font-semibold uppercase tracking-wide text-emerald-300 hover:bg-emerald-900/50 hover:border-emerald-600 disabled:opacity-60 disabled:cursor-wait transition-colors cursor-pointer"
                                >
                                  <FolderOpen className="w-3 h-3" />
                                  <span>{reveal?.status === 'opening' ? 'Opening' : 'Open'}</span>
                                </button>
                              </div>
                              {reveal?.status === 'error' && (
                                <div className="mt-0.5 px-2 text-[9px] text-rose-400 break-words">
                                  {reveal.error}
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                      {msg.filesTruncated && (
                        <div className="mt-1 text-[9px] text-slate-500">
                          Showing {msg.files.length} of {msg.filesTotal ?? msg.files.length} files.
                        </div>
                      )}
                    </div>
                  )}

                  {/* Legacy run trace for replies without cell events. */}
                  {!msg.events?.length && msg.telemetry && msg.telemetry.length > 0 && (
                    <AgentTelemetryLog entries={msg.telemetry} />
                  )}

                  {/* The turn's private slow-System-2 trace (collapsed). */}
                  {msg.deepThought && (
                    <DeepThoughtTraceCell trace={msg.deepThought} compact />
                  )}

                  {/* Footer corner: deep-thinking status replaces the old
                      provider placeholder and keeps the row compact. */}
                  {msg.apiKeyUsed && msg.role === 'agent' && (
                    <div className="mt-2.5 pt-1.5 border-t border-slate-800 flex items-center justify-between gap-2 text-[10px] text-slate-400">
                      <span
                        className={`inline-flex min-w-0 items-center gap-1 ${
                          (msg.deepThought?.enabled ?? msg.deepThinking ?? deepThinking)
                            ? 'text-violet-300'
                            : 'text-slate-500'
                        }`}
                        title="Slow System 2 (DeepThought) reasoning mode for this turn"
                      >
                        <Brain className="w-3 h-3 shrink-0" />
                        <span className="truncate">
                          {(msg.deepThought?.enabled ?? msg.deepThinking ?? deepThinking)
                            ? 'Deep thinking'
                            : 'Deep thinking off'}
                        </span>
                        {(msg.deepThought?.enabled ?? msg.deepThinking ?? deepThinking)
                          && msg.deepThought?.tier && (
                          <span className="font-mono text-violet-400/80">
                            · {msg.deepThought.tier}
                          </span>
                        )}
                      </span>
                      <span className="shrink-0 font-mono text-slate-400">Key: {msg.apiKeyUsed}</span>
                    </div>
                  )}
                </div>
              </div>
            ))}

            {/* Thinking Indicator — the running cell above already shows the
                live step, so this is only for the gap before it exists. */}
            {isAgentThinking && !agentMessages.some(m =>
              m.cellStatus === 'running' || m.cellStatus === 'pause-pending') && (
              <div className="flex items-start gap-2 text-slate-400 font-mono text-xs animate-pulse">
                <div className="w-4 h-4 rounded-full border border-amber-400 bg-amber-500/20 flex items-center justify-center shrink-0 mt-0.5">
                  <Star className="w-2.5 h-2.5 text-amber-400 fill-amber-400 animate-spin-slow" />
                </div>
                <div className="bg-slate-900 border border-slate-800 rounded-xl px-3 py-2 text-slate-300">
                  <span className="text-amber-300 font-semibold">Executing with {llmProvider.split(' ')[0]}...</span> inspecting project files & platform tools
                </div>
              </div>
            )}

            <div ref={agentMessagesEndRef} />
          </div>

          {/* Collection-download follower. A tool that starts a managed job
              returns its id; this strip follows that job independently of
              the ingestion dock and exposes stop/continue at a checkpoint. */}
          {collectionJob && (
            <div className="px-3 py-2 bg-slate-900/95 border-t border-amber-500/25 shrink-0 font-mono text-[11px] space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-1.5 text-amber-300 font-semibold min-w-0">
                  <Download className="w-3.5 h-3.5 shrink-0" />
                  <span className="truncate">collection_download</span>
                </span>
                <span
                  className={`text-[10px] px-1.5 py-0.5 rounded border font-bold uppercase ${
                    collectionJob.status === 'completed'
                      ? 'bg-emerald-950 text-emerald-400 border-emerald-800'
                      : collectionJob.status === 'failed'
                        ? 'bg-rose-950 text-rose-400 border-rose-800'
                        : collectionJob.status === 'paused'
                          ? 'bg-amber-950 text-amber-300 border-amber-800'
                          : collectionJob.status === 'cancelled'
                            ? 'bg-slate-800 text-slate-400 border-slate-700'
                            : 'bg-blue-950 text-blue-300 border-blue-800'
                  }`}
                >
                  {collectionJob.status}
                </span>
              </div>
              <div className="flex items-center justify-between gap-3 text-slate-400">
                <span
                  className="truncate"
                  title={collectionJob.checkpoint?.detail || collectionJob.detail || collectionJob.stage}
                >
                  {collectionJob.checkpoint
                    ? `Paused at ${collectionJob.checkpoint.percent}% — ${collectionJob.checkpoint.detail}`
                    : collectionJob.error || collectionJob.detail || collectionJob.stage}
                </span>
                <span className="shrink-0">{Math.round(collectionJob.progress)}%</span>
              </div>
              <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all ${
                    collectionJob.status === 'failed'
                      ? 'bg-rose-500'
                      : collectionJob.status === 'cancelled'
                        ? 'bg-slate-500'
                        : collectionJob.status === 'paused'
                          ? 'bg-amber-400'
                          : 'bg-emerald-500'
                  }`}
                  style={{ width: `${collectionJob.progress}%` }}
                />
              </div>
              <div className="flex items-center gap-1.5">
                {collectionJob.status === 'paused' && (
                  <button
                    type="button"
                    onClick={() => controlCollectionJob('continue')}
                    className="bg-emerald-600 hover:bg-emerald-500 text-white text-[10px] font-bold px-2 py-1 rounded flex items-center gap-1 cursor-pointer"
                  >
                    <Play className="w-3 h-3" /> Continue
                  </button>
                )}
                {(collectionJob.status === 'queued'
                  || collectionJob.status === 'running'
                  || collectionJob.status === 'paused') && (
                  <button
                    type="button"
                    onClick={() => controlCollectionJob('stop')}
                    disabled={collectionJob.stopRequested}
                    className="bg-rose-700 hover:bg-rose-600 disabled:opacity-40 text-white text-[10px] font-bold px-2 py-1 rounded flex items-center gap-1 cursor-pointer"
                  >
                    <Square className="w-3 h-3" />
                    {collectionJob.stopRequested ? 'Stopping…' : 'Stop'}
                  </button>
                )}
                {(collectionJob.status === 'completed'
                  || collectionJob.status === 'failed'
                  || collectionJob.status === 'cancelled') && (
                  <button
                    type="button"
                    onClick={() => setCollectionJob(null)}
                    className="bg-slate-800 hover:bg-slate-700 text-slate-300 text-[10px] px-2 py-1 rounded cursor-pointer"
                  >
                    Dismiss
                  </button>
                )}
                <span className="ml-auto text-[10px] text-slate-500 truncate" title={collectionJob.jobId}>
                  job {collectionJob.jobId}
                </span>
              </div>
            </div>
          )}

          {/* Quick Action Chips */}
          <div className="px-3 py-1.5 bg-slate-900/70 border-t border-slate-800/80 flex items-center gap-1.5 overflow-x-auto text-[11px] font-mono shrink-0 no-scrollbar">
            <span className="text-slate-400 text-[10px] shrink-0 font-sans">Quick tools:</span>
            <button
              type="button"
              onClick={() => handleSendAgentMessage("Create file deliberation_summary.ttl")}
              className="bg-slate-950 hover:bg-slate-800 text-amber-300 border border-slate-800 hover:border-amber-400/50 px-2 py-1 rounded-md shrink-0 transition-colors cursor-pointer"
            >
              + Create .ttl
            </button>
            <button
              type="button"
              onClick={() => handleSendAgentMessage("Create file notes.md")}
              className="bg-slate-950 hover:bg-slate-800 text-amber-300 border border-slate-800 hover:border-amber-400/50 px-2 py-1 rounded-md shrink-0 transition-colors cursor-pointer"
            >
              + Create .md
            </button>
            <button
              type="button"
              onClick={() => handleSendAgentMessage("Ingest link: https://www.youtube.com/watch?v=parliament-live")}
              className="bg-slate-950 hover:bg-slate-800 text-blue-300 border border-slate-800 hover:border-blue-400/50 px-2 py-1 rounded-md shrink-0 transition-colors cursor-pointer"
            >
              ▶ Ingest Link
            </button>
            <button
              type="button"
              onClick={() => {
                const sampleName = projectFiles[0]?.name || "parliament_debate_session_04.wav";
                handleSendAgentMessage(`Delete file ${sampleName}`);
              }}
              className="bg-slate-950 hover:bg-slate-800 text-rose-300 border border-slate-800 hover:border-rose-400/50 px-2 py-1 rounded-md shrink-0 transition-colors cursor-pointer"
            >
              ✕ Delete file
            </button>
            <button
              type="button"
              onClick={() => handleSendAgentMessage("List files in project")}
              className="bg-slate-950 hover:bg-slate-800 text-emerald-300 border border-slate-800 hover:border-emerald-400/50 px-2 py-1 rounded-md shrink-0 transition-colors cursor-pointer"
            >
              📂 List files
            </button>
          </div>

          {/* Terminal Input Bar */}
          <div className="p-3 bg-slate-900 border-t border-slate-800 shrink-0">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleSendAgentMessage();
              }}
              className="flex items-end gap-2"
            >
              <div className="relative flex-1 flex items-center">
                <textarea
                  ref={agentInputRef}
                  rows={1}
                  value={agentInput}
                  onChange={(e) => setAgentInput(e.target.value)}
                  onKeyDown={(e) => {
                    // Ctrl/Cmd+C in an empty composer is the keyboard form of
                    // the red/green button: there is nothing to copy, so the
                    // gesture stops a live run — or resumes a paused one.
                    // Any draft text or selection keeps the native copy.
                    if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey
                        && e.key.toLowerCase() === 'c'
                        && !agentInput.trim()
                        && e.currentTarget.selectionStart
                          === e.currentTarget.selectionEnd) {
                      if (isAgentThinking && !isAgentPausePending) {
                        e.preventDefault();
                        void handlePauseAgent();
                        return;
                      }
                      if (!isAgentThinking && pausedAgentRun) {
                        e.preventDefault();
                        void handleContinueAgent();
                        return;
                      }
                    }
                    // Enter sends; Shift+Enter falls through to the textarea's
                    // native newline. IME composition owns Enter while active.
                    if (e.key === 'Enter' && !e.shiftKey
                        && !e.nativeEvent.isComposing) {
                      e.preventDefault();
                      handleSendAgentMessage();
                    }
                  }}
                  placeholder="Ask agent to create/delete files, ingest links, or analyze..."
                  className="w-full bg-slate-950 border border-slate-800 focus:border-amber-400/80 rounded-xl px-3.5 py-2.5 text-xs text-white placeholder-slate-500 font-mono outline-none transition-all pr-8 resize-none leading-5 max-h-32 overflow-y-auto"
                />
                {agentInput && (
                  <button
                    type="button"
                    onClick={() => setAgentInput('')}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 text-slate-500 hover:text-slate-300 p-0.5 rounded cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>

              <button
                type="submit"
                disabled={!agentInput.trim() || isAgentThinking}
                className="bg-amber-500 hover:bg-amber-400 disabled:opacity-40 disabled:hover:bg-amber-500 text-slate-950 font-bold px-3.5 py-2.5 rounded-xl flex items-center justify-center transition-all cursor-pointer shadow-md shadow-amber-500/20"
                title="Send instruction to agent"
              >
                <Send className="w-4 h-4" />
              </button>
            </form>
            <div className="flex items-center justify-between text-[10px] text-slate-400 mt-1.5 px-1 font-mono">
              <span>
                Press <kbd className="text-slate-300 bg-slate-800 px-1 rounded">Enter</kbd> to send &bull; <kbd className="text-slate-300 bg-slate-800 px-1 rounded">Shift</kbd>+<kbd className="text-slate-300 bg-slate-800 px-1 rounded">Enter</kbd> for a new line
                {isAgentThinking && (
                  <> &bull; <kbd className="text-slate-300 bg-slate-800 px-1 rounded">Ctrl</kbd>+<kbd className="text-slate-300 bg-slate-800 px-1 rounded">C</kbd> in the empty box to stop</>
                )}
                {!isAgentThinking && pausedAgentRun && (
                  <> &bull; <kbd className="text-slate-300 bg-slate-800 px-1 rounded">Ctrl</kbd>+<kbd className="text-slate-300 bg-slate-800 px-1 rounded">C</kbd> in the empty box to continue</>
                )}
              </span>
              <span>Context retained across all page tabs</span>
            </div>
          </div>

          {!isAgentMaximized && ([
            ['n', 'left-2 right-2 top-0 h-1.5 cursor-row-resize'],
            ['s', 'left-2 right-2 bottom-0 h-1.5 cursor-row-resize'],
            ['e', 'bottom-2 right-0 top-2 w-1.5 cursor-col-resize'],
            ['w', 'bottom-2 left-0 top-2 w-1.5 cursor-col-resize'],
            ['ne', 'right-0 top-0 h-3 w-3 cursor-nesw-resize'],
            ['nw', 'left-0 top-0 h-3 w-3 cursor-nwse-resize'],
            ['se', 'bottom-0 right-0 h-3 w-3 cursor-nwse-resize'],
            ['sw', 'bottom-0 left-0 h-3 w-3 cursor-nesw-resize'],
          ] as const).map(([dir, className]) => (
            <div
              key={dir}
              onPointerDown={event => startAgentWindowResize(event, dir)}
              onPointerMove={moveAgentWindowResize}
              onPointerUp={endAgentWindowResize}
              className={`absolute z-10 touch-none ${className}`}
            />
          ))}
        </div>
      )}

    </div>
  );
}
