import { GraphNode, GraphEdge, BatchJob, TelemetryLog, SparqlPreset, WelfareSpeaker, DivergenceTerm } from '../types';

export const INITIAL_NODES: GraphNode[] = [
  {
    id: 'issue-surplus',
    uri: '<ex:Issue_Surplus_2026>',
    label: 'Surplus Allocation 2026',
    type: 'ibis:Issue',
    x: 300,
    y: 200,
    r: 26,
    color: '#fbbf24',
    textColor: '#fbbf24',
    degreeIn: 3,
    degreeOut: 0,
    betweenness: 0.89,
    claimText: 'How should the fiscal 2026 student council operational surplus (€185,000) be allocated across competing academic and welfare demands?',
    groundingPath: '[Council Agenda 2026.pdf Item #4] → [Unanimous Motion]',
    speaker: 'Council Chair · ex:SpeechAct_0001',
    durationSec: 18.2,
    audioChunk: '00:00:15 - 00:00:33',
    timeStartSec: 15,
    quote: 'Item 4 on the senate docket: deliberating and allocating the 2026 council operational surplus.'
  },
  {
    id: 'pos-comp',
    uri: '<ex:Pos_Comp_01>',
    label: 'Prioritize Computing Labs',
    type: 'ibis:Position',
    x: 200,
    y: 135,
    r: 20,
    color: '#45dfa4',
    textColor: '#45dfa4',
    degreeIn: 1,
    degreeOut: 2,
    betweenness: 0.28,
    claimText: 'Channel 70% of surplus towards renewing campus high-performance compute clusters and research workstation nodes.',
    groundingPath: '[Turn 184 Diarization] → [Audio Chunk 00:07:12] → [Inv I-IV Validated]',
    speaker: 'Representative Alex · ex:SpeechAct_0184',
    durationSec: 21.4,
    audioChunk: '00:07:12 - 00:07:33',
    timeStartSec: 432,
    quote: 'Our machine learning laboratory has a queue wait time of 48 hours for student master theses. Computing equipment is critical.'
  },
  {
    id: 'pos-housing',
    uri: '<ex:Pos_Housing_02>',
    label: 'Subsidize Student Housing',
    type: 'ibis:Position',
    x: 400,
    y: 135,
    r: 22,
    color: '#ffb4ab',
    textColor: '#ffb4ab',
    degreeIn: 1,
    degreeOut: 3,
    betweenness: 0.34,
    claimText: 'Subsidize graduate and undergraduate student housing from 2026 budget surplus.',
    groundingPath: '[Turn 412 Diarization] → [Audio Chunk 00:14:28] → [Inv I-IV Validated]',
    speaker: 'Representative Maria · ex:SpeechAct_0412',
    durationSec: 24.8,
    audioChunk: '00:14:28 - 00:14:52',
    timeStartSec: 868,
    quote: 'We cannot sanction another hardware upgrade when 40% of graduate assistants spend over half their stipend on dorm vouchers.',
    rebutsTargetId: 'pos-comp',
    rebuttalScore: 0.85
  },
  {
    id: 'agent-alex',
    uri: '<ex:Agent_Alex>',
    label: 'Rep. Alex',
    type: 'schema:Person',
    x: 88,
    y: 91,
    r: 14,
    color: '#8ed5ff',
    textColor: '#dee2f5',
    degreeIn: 0,
    degreeOut: 1,
    betweenness: 0.12,
    claimText: 'Delegate for School of Electrical & Computer Engineering.',
    groundingPath: '[Roster Credentials 2025/2026] → [Verified Delegate]',
    speaker: 'Rep. Alex',
    durationSec: 15.0,
    audioChunk: '00:06:50 - 00:07:05',
    timeStartSec: 410,
    quote: 'Standing on behalf of STEM faculties.'
  },
  {
    id: 'agent-maria',
    uri: '<ex:Agent_Maria>',
    label: 'Rep. Maria',
    type: 'schema:Person',
    x: 510,
    y: 91,
    r: 14,
    color: '#8ed5ff',
    textColor: '#dee2f5',
    degreeIn: 0,
    degreeOut: 1,
    betweenness: 0.19,
    claimText: 'Delegate for Graduate Student Union & Housing Welfare Committee.',
    groundingPath: '[Roster Credentials 2025/2026] → [Verified Delegate]',
    speaker: 'Rep. Maria',
    durationSec: 20.0,
    audioChunk: '00:14:00 - 00:14:20',
    timeStartSec: 840,
    quote: 'Advocating for basic welfare rights and student living security.'
  },
  {
    id: 'concept-academic',
    uri: '<ex:Concept_Academic>',
    label: 'Academic Output',
    type: 'skos:Concept',
    x: 100,
    y: 235,
    r: 10,
    color: '#ce9bff',
    textColor: '#ce9bff',
    degreeIn: 0,
    degreeOut: 1,
    betweenness: 0.08,
    claimText: 'Ontological concept mapping for peer-reviewed publication rates, thesis completion delays, and laboratory productivity.'
  },
  {
    id: 'concept-housing-insecurity',
    uri: '<ex:Concept_Housing_Insec>',
    label: 'Housing Insecurity 40%',
    type: 'skos:Concept',
    x: 495,
    y: 235,
    r: 12,
    color: '#ce9bff',
    textColor: '#ce9bff',
    degreeIn: 0,
    degreeOut: 2,
    betweenness: 0.41,
    claimText: 'Empirical survey indicator showing 41.2% student vulnerability to citywide rent hyperinflation.',
    isMentalTool: true
  }
];

export const INITIAL_EDGES: GraphEdge[] = [
  {
    id: 'edge-comp-issue',
    source: 'pos-comp',
    target: 'issue-surplus',
    label: 'ibis:respondsTo',
    type: 'ibis:respondsTo',
    color: '#45dfa4'
  },
  {
    id: 'edge-housing-issue',
    source: 'pos-housing',
    target: 'issue-surplus',
    label: 'ibis:respondsTo',
    type: 'ibis:respondsTo',
    color: '#8ed5ff'
  },
  {
    id: 'edge-rebuttal',
    source: 'pos-housing',
    target: 'pos-comp',
    label: 'ibis:rebuts [0.85]',
    type: 'ibis:rebuts',
    color: '#ffb4ab',
    dashed: true,
    score: 0.85
  },
  {
    id: 'edge-alex-comp',
    source: 'pos-comp',
    target: 'agent-alex',
    label: 'prov:wasAttributedTo',
    type: 'prov:wasAttributedTo',
    color: '#8ed5ff'
  },
  {
    id: 'edge-maria-housing',
    source: 'pos-housing',
    target: 'agent-maria',
    label: 'prov:wasAttributedTo',
    type: 'prov:wasAttributedTo',
    color: '#8ed5ff'
  },
  {
    id: 'edge-concept-acad',
    source: 'concept-academic',
    target: 'pos-comp',
    label: 'skos:related',
    type: 'skos:related',
    color: '#ce9bff'
  },
  {
    id: 'edge-concept-house',
    source: 'concept-housing-insecurity',
    target: 'pos-housing',
    label: 'skos:related',
    type: 'skos:related',
    color: '#ce9bff'
  },
  {
    id: 'edge-mental-reframes',
    source: 'concept-housing-insecurity',
    target: 'issue-surplus',
    label: '⚡ MT_k: ibis:reframes',
    type: 'ibis:reframes',
    color: '#fbbf24',
    isMentalTool: true
  }
];

export const INITIAL_BATCH_JOBS: BatchJob[] = [
  {
    id: 'BATCH_20260912_8F3A',
    name: 'BATCH_20260912_8F3A',
    status: 'Completed',
    speechActsCount: 38,
    detail: '38 speech acts · manifest.json',
    zipSize: '18.4 MB'
  },
  {
    id: 'BATCH_20260912_4D12',
    name: 'BATCH_20260912_4D12',
    status: 'Ingesting ASR',
    speechActsCount: 14,
    detail: 'Chunk 14/38 turns · 16kHz mono',
    eta: '1.4m'
  },
  {
    id: 'BATCH_20260911_9C01',
    name: 'BATCH_20260911_9C01',
    status: 'Completed',
    speechActsCount: 24,
    detail: '24 speech acts · manifest.json',
    zipSize: '12.1 MB'
  }
];

export const INITIAL_TELEMETRY_LOGS: TelemetryLog[] = [
  {
    id: 'log-1',
    timestamp: '14:02:11',
    source: 'VLM →',
    message: 'Transcribed 4 pages via Qwen2.5-VL-72B (Council_Agenda_2026.pdf)',
    colorClass: 'text-tertiary'
  },
  {
    id: 'log-2',
    timestamp: '14:02:13',
    source: 'INVARIANTS →',
    message: 'Filtered 12 phatic turns; auto-bound 2 isolated entities to ibis:Issue',
    colorClass: 'text-secondary'
  },
  {
    id: 'log-3',
    timestamp: '14:02:14',
    source: 'ASR →',
    message: 'Whisper Large-v3 extracted 38 speech acts (el-GR, 16kHz mono)',
    colorClass: 'text-primary'
  },
  {
    id: 'log-4',
    timestamp: '14:02:15',
    source: 'RDFLIB →',
    message: 'Emitted 142 triples to graph.ttl (0 float nodes)',
    colorClass: 'text-amber-300'
  }
];

export const SPARQL_PRESETS: SparqlPreset[] = [
  {
    id: 'preset-1',
    title: '1. Claim Justification Rationality (Jc)',
    description: 'Measures epistemic grounding density across asserted positions vs explicit rebuttals.',
    query: `PREFIX ibis: <http://purl.org/ibis#>
PREFIX prov: <http://www.w3.org/ns/prov#>
PREFIX aif:  <http://www.arg.dundee.ac.uk/aif#>
SELECT ?speaker ?posLabel (COUNT(?rebut) AS ?rebutCount) WHERE {
  ?issue a ibis:Issue .
  ?pos ibis:respondsTo ?issue ;
       ibis:label ?posLabel ;
       prov:wasAttributedTo ?speaker .
  OPTIONAL { ?rebut ibis:rebuts ?pos }
} GROUP BY ?speaker ?posLabel`,
    columns: ['?speaker', '?posLabel', '?rebutCount'],
    rows: [
      { '?speaker': 'Rep. Alex', '?posLabel': 'Computing Labs', '?rebutCount': '1' },
      { '?speaker': 'Rep. Maria', '?posLabel': 'Student Housing', '?rebutCount': '1' },
      { '?speaker': 'Council Chair', '?posLabel': 'Balanced Split', '?rebutCount': '0' }
    ]
  },
  {
    id: 'preset-2',
    title: '2. Discourse Reciprocity (R)',
    description: 'Calculates the ratio of inter-party engagements vs intra-coalition affirmation speech acts.',
    query: `PREFIX ibis: <http://purl.org/ibis#>
PREFIX prov: <http://www.w3.org/ns/prov#>
SELECT ?sourceSpeaker ?targetSpeaker (COUNT(?rel) AS ?exchanges) WHERE {
  ?pos1 prov:wasAttributedTo ?sourceSpeaker .
  ?pos2 prov:wasAttributedTo ?targetSpeaker .
  ?pos1 (ibis:rebuts|ibis:respondsTo) ?pos2 .
  FILTER(?sourceSpeaker != ?targetSpeaker)
} GROUP BY ?sourceSpeaker ?targetSpeaker ORDER BY DESC(?exchanges)`,
    columns: ['?sourceSpeaker', '?targetSpeaker', '?exchanges'],
    rows: [
      { '?sourceSpeaker': 'Rep. Maria', '?targetSpeaker': 'Rep. Alex', '?exchanges': '3' },
      { '?sourceSpeaker': 'Rep. Alex', '?targetSpeaker': 'Rep. Maria', '?exchanges': '2' },
      { '?sourceSpeaker': 'Council Chair', '?targetSpeaker': 'Rep. Maria', '?exchanges': '1' }
    ]
  },
  {
    id: 'preset-3',
    title: '3. Procedural Equality (1 - Gini)',
    description: 'Audits floor time symmetry and claim generation distribution across delegates.',
    query: `PREFIX prov: <http://www.w3.org/ns/prov#>
PREFIX ex:   <http://example.org/delib#>
SELECT ?speaker (SUM(?dur) AS ?totalSeconds) (COUNT(?act) AS ?actCount) WHERE {
  ?act a ex:SpeechAct ;
       prov:wasAttributedTo ?speaker ;
       ex:durationSeconds ?dur .
} GROUP BY ?speaker ORDER BY DESC(?totalSeconds)`,
    columns: ['?speaker', '?totalSeconds', '?actCount'],
    rows: [
      { '?speaker': 'Rep. Maria', '?totalSeconds': '384.6s', '?actCount': '9' },
      { '?speaker': 'Rep. Alex', '?totalSeconds': '342.1s', '?actCount': '8' },
      { '?speaker': 'Council Chair', '?totalSeconds': '198.4s', '?actCount': '4' }
    ]
  },
  {
    id: 'preset-4',
    title: '4. Hub-Node Centrality (Whub)',
    description: 'Identifies critical deliberation bottleneck issues connecting competing policy proposals.',
    query: `PREFIX ibis: <http://purl.org/ibis#>
SELECT ?issue (COUNT(?pos) AS ?inDegree) (AVG(?score) AS ?meanRebutScore) WHERE {
  ?pos ibis:respondsTo ?issue .
  OPTIONAL { ?rebut ibis:rebuts ?pos ; ibis:weight ?score }
} GROUP BY ?issue ORDER BY DESC(?inDegree)`,
    columns: ['?issue', '?inDegree', '?meanRebutScore'],
    rows: [
      { '?issue': 'Surplus Allocation 2026', '?inDegree': '2', '?meanRebutScore': '0.85' },
      { '?issue': 'Library Opening Hours', '?inDegree': '1', '?meanRebutScore': '0.40' }
    ]
  },
  {
    id: 'preset-5',
    title: '5. Democratic Quality Dashboard (Q)',
    description: 'Comprehensive Habermasian composite scoring index across all validated sessions.',
    query: `PREFIX ex: <http://example.org/habermas#>
SELECT ?session ?justification ?equality ?reciprocity ?compositeScore WHERE {
  ?session ex:jc ?justification ;
           ex:pe ?equality ;
           ex:dr ?reciprocity ;
           ex:qScore ?compositeScore .
} ORDER BY DESC(?compositeScore)`,
    columns: ['?session', '?justification', '?equality', '?reciprocity', '?compositeScore'],
    rows: [
      { '?session': 'Run #104 [Budget 2026]', '?justification': '0.76', '?equality': '0.88', '?reciprocity': '0.94', '?compositeScore': '0.86 Robust' },
      { '?session': 'Run #103 [Parliament]', '?justification': '0.62', '?equality': '0.74', '?reciprocity': '0.69', '?compositeScore': '0.68 Moderate' }
    ]
  }
];

export const WELFARE_SPEAKERS: WelfareSpeaker[] = [
  { speaker: 'Rep. Alex', marginal: 0.38, tokens: 46.8, weight: 6.84 },
  { speaker: 'Rep. Maria', marginal: 0.44, tokens: 54.2, weight: 7.36 },
  { speaker: 'Council Chair', marginal: 0.18, tokens: 22.2, weight: 4.71 }
];

export const DIVERGENCE_TERMS: DivergenceTerm[] = [
  { term: '"computing clusters"', zScore: 3.84, faction: 'Faction A', color: 'text-secondary' },
  { term: '"dormitory subsidy"', zScore: -4.12, faction: 'Faction B', color: 'text-rose-400' },
  { term: '"grad stipends"', zScore: -3.20, faction: 'Faction B', color: 'text-tertiary' }
];

export const RAW_TURTLE_SAMPLE = `@prefix ibis: <http://purl.org/ibis#> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix aif:  <http://www.arg.dundee.ac.uk/aif#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix ex:   <http://example.org/delib#> .

ex:Issue_Surplus_2026 a ibis:Issue ;
    ibis:label "Surplus Allocation 2026" ;
    aif:claimText "How should the fiscal 2026 student council surplus be allocated?" .

ex:Pos_Comp_01 a ibis:Position ;
    ibis:label "Prioritize Computing Labs" ;
    ibis:respondsTo ex:Issue_Surplus_2026 ;
    prov:wasAttributedTo ex:Agent_Alex ;
    skos:related ex:Concept_Academic .

ex:Pos_Housing_02 a ibis:Position ;
    ibis:label "Subsidize Student Housing" ;
    ibis:respondsTo ex:Issue_Surplus_2026 ;
    ibis:rebuts ex:Pos_Comp_01 ;
    prov:wasAttributedTo ex:Agent_Maria ;
    skos:related ex:Concept_Housing_Insec .

ex:Concept_Housing_Insec skos:prefLabel "Housing Insecurity 40%" ;
    ex:reframes ex:Issue_Surplus_2026 .
`;
