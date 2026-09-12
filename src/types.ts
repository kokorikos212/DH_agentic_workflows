export type NodeType =
  | 'ibis:Issue'
  | 'ibis:Position'
  | 'ibis:rebuts'
  | 'schema:Person'
  | 'skos:Concept';

export type EdgeType =
  | 'ibis:respondsTo'
  | 'ibis:rebuts'
  | 'prov:wasAttributedTo'
  | 'skos:related'
  | 'ibis:reframes';

export interface GraphNode {
  id: string;
  uri: string;
  label: string;
  type: NodeType;
  x: number;
  y: number;
  r?: number;
  color: string;
  textColor?: string;
  degreeIn: number;
  degreeOut: number;
  betweenness: number;
  claimText?: string;
  groundingPath?: string;
  speaker?: string;
  durationSec?: number;
  audioChunk?: string;
  timeStartSec?: number;
  quote?: string;
  rebutsTargetId?: string;
  rebuttalScore?: number;
  isMentalTool?: boolean;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  label: EdgeType | string;
  type: EdgeType;
  color: string;
  dashed?: boolean;
  score?: number;
  markerEnd?: string;
  curvature?: number;
  filter?: string;
  isMentalTool?: boolean;
}

export interface BatchJob {
  id: string;
  name: string;
  status: 'Completed' | 'Ingesting ASR' | 'Pending';
  speechActsCount: number;
  detail: string;
  eta?: string;
  zipSize?: string;
}

export interface TelemetryLog {
  id: string;
  timestamp: string;
  source: string;
  message: string;
  colorClass: string;
}

export interface SparqlPreset {
  id: string;
  title: string;
  description: string;
  query: string;
  columns: string[];
  rows: Array<Record<string, string | number>>;
}

export interface HabermasMetric {
  id: string;
  name: string;
  value: string;
  status: string;
  query: string;
}

export interface WelfareSpeaker {
  speaker: string;
  marginal: number;
  tokens: number;
  weight: number;
}

export interface DivergenceTerm {
  term: string;
  zScore: number;
  faction: string;
  color: string;
}

export type ActiveNavTab =
  | 'workbench'
  | 'ingestion'
  | 'visualizer'
  | 'sparql'
  | 'consensus'
  | 'terminal';
