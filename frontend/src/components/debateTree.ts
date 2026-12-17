/** Turn an APOPSIS snapshot into the reply tree its edges already describe.
 *
 * A snapshot is a graph: every position has one or more outgoing arguments,
 * and each argument's `to` names the Issue or another position. The live
 * view renders one card per position and lists its outgoing arguments, which
 * loses the parent/child structure. This module keeps that structure and
 * returns roots, children and the diagnostics a log overview needs.
 *
 * It is deliberately pure and UI-free so the same result can be checked
 * without a browser. Network snapshots mark every argument `supports` while
 * their `source_relation` still says `respondsTo`; the display edge kind
 * therefore prefers relation/move over mapping. Scoring is never modified. */

import type {
  ApopsisLiveArgument,
  ApopsisLivePosition,
  ApopsisLiveSnapshot,
} from '../api';

export type DebateEdgeKind =
  | 'supports'
  | 'objectsTo'
  | 'respondsTo'
  | 'endorses'
  | 'reframe'
  | 'unknown';

export interface DebateEdge {
  key: string;
  kind: DebateEdgeKind;
  label: string;
  mapping: string;
  sourceRelation: string;
  annotation: string | null;
  aspect: string | null;
  evidenceIds: string[];
  acceptance?: number | null;
  quality?: number | null;
  argument: ApopsisLiveArgument | null;
  /** The target position key, or `null` when this edge points at the Issue. */
  targetKey: string | null;
  targetLabel: string;
}

export interface DebateNode {
  key: string;
  turnIndex: number;
  position: ApopsisLivePosition;
  /** The edge that placed this node under its primary parent; null for roots. */
  incoming: DebateEdge | null;
  children: DebateNode[];
  /** Other outgoing edges when a position targets more than one parent. */
  extraEdges: DebateEdge[];
  /** -1 until the tree walk reaches the node. */
  depth: number;
  cycle: boolean;
}

export interface DebateTreeStats {
  positions: number;
  edges: number;
  roots: number;
  maxDepth: number;
  cycles: number;
  /** Edges whose target is not a position in this snapshot. */
  unresolved: string[];
}

export interface DebateTree {
  roots: DebateNode[];
  nodes: DebateNode[];
  byKey: Map<string, DebateNode>;
  stats: DebateTreeStats;
}

export interface DebateVoteSummary {
  accept: number;
  reject: number;
  abstain: number;
}

const EDGE_LABEL: Record<DebateEdgeKind, string> = {
  supports: 'supports',
  objectsTo: 'objects to',
  respondsTo: 'responds to',
  endorses: 'endorses',
  reframe: 'reframes',
  unknown: 'links to',
};

function stripUrn(value: string): string {
  return value.startsWith('urn:apopsis:')
    ? value.slice('urn:apopsis:'.length)
    : value;
}

function numericSuffix(value: string): number | null {
  const match = value.match(/(\d+)$/);
  if (!match) return null;
  const number = Number(match[1]);
  return Number.isFinite(number) ? number : null;
}

function targetTurnIndex(value: string): number | null {
  const text = value.trim();
  if (!/^(?:turn|position)[_:-]/i.test(text)) return null;
  return numericSuffix(text);
}

function isIssueTarget(value: string): boolean {
  const text = stripUrn(value.trim()).toLowerCase();
  return !text || text === 'topic' || text === 'issue'
    || text.startsWith('issue:');
}

interface ResolvedTarget {
  key: string | null;
  label: string;
  unresolved: string | null;
}

function resolveTarget(
  raw: string,
  byKey: Map<string, ApopsisLivePosition>,
  byTurn: Map<number, ApopsisLivePosition>,
): ResolvedTarget {
  const text = stripUrn(String(raw ?? '').trim());
  if (isIssueTarget(text)) {
    return { key: null, label: 'issue', unresolved: null };
  }
  const direct = byKey.get(text);
  if (direct) {
    return {
      key: direct.key,
      label: direct.label || direct.speaker || text,
      unresolved: null,
    };
  }
  const turn = targetTurnIndex(text);
  const byNumber = turn === null ? undefined : byTurn.get(turn);
  if (byNumber) {
    return {
      key: byNumber.key,
      label: byNumber.label || byNumber.speaker || text,
      unresolved: null,
    };
  }
  return { key: null, label: text, unresolved: text };
}

/** Prefer what the relation says over the generic scoring mapping.
 *
 * Network snapshots emit every argument as `supports`, including reactions
 * whose `source_relation` is `ibis:respondsTo`. Displaying those as "pro"
 * would misdescribe the conversation; the scoring mapping stays untouched. */
function edgeKind(
  mapping: string,
  sourceRelation: string,
  move: string,
  annotation: string,
): DebateEdgeKind {
  const mappingText = mapping.toLowerCase();
  const relationText = sourceRelation.toLowerCase();
  const moveText = move.toLowerCase();
  const annotationText = annotation.toLowerCase();
  if (annotationText === 'reframe') return 'reframe';
  if (mappingText === 'objectsto') return 'objectsTo';
  if (mappingText === 'respondsto') return 'respondsTo';
  if (relationText.endsWith('endorses')) return 'endorses';
  if (relationText.endsWith('respondsto') || relationText.endsWith('replies')) {
    return 'respondsTo';
  }
  if (moveText.includes('reaction')) return 'respondsTo';
  if (mappingText === 'supports') return 'supports';
  return 'unknown';
}

export function debateEdgeLabel(kind: DebateEdgeKind): string {
  return EDGE_LABEL[kind];
}

function makeEdge(
  argument: ApopsisLiveArgument,
  byKey: Map<string, ApopsisLivePosition>,
  byTurn: Map<number, ApopsisLivePosition>,
): DebateEdge {
  const mapping = String(argument.mapping ?? '');
  const sourceRelation = String(argument.source_relation ?? '');
  const annotation = argument.annotation == null
    ? null
    : String(argument.annotation);
  const aspect = argument.aspect == null ? null : String(argument.aspect);
  const resolved = resolveTarget(String(argument.to ?? ''), byKey, byTurn);
  const kind = edgeKind(mapping, sourceRelation, '', annotation ?? '');
  return {
    key: argument.key,
    kind,
    label: debateEdgeLabel(kind),
    mapping,
    sourceRelation,
    annotation,
    aspect,
    evidenceIds: [...(argument.evidence_ids ?? [])],
    acceptance: argument.acceptance,
    quality: argument.quality,
    argument,
    targetKey: resolved.key,
    targetLabel: resolved.label,
  };
}

function synthesizedEdges(
  position: ApopsisLivePosition,
  byKey: Map<string, ApopsisLivePosition>,
  byTurn: Map<number, ApopsisLivePosition>,
): DebateEdge[] {
  const targets = position.targets ?? [];
  const relations = position.relations
    ?? (position.relation ? [position.relation] : []);
  return targets.map((target, index) => {
    const sourceRelation = String(
      relations[index] ?? relations[0] ?? position.relation ?? '');
    const kind = edgeKind(
      '', sourceRelation, String(position.move ?? ''), '');
    const resolved = resolveTarget(String(target), byKey, byTurn);
    return {
      key: `synthetic:${position.key}:${index}`,
      kind,
      label: debateEdgeLabel(kind),
      mapping: '',
      sourceRelation,
      annotation: null,
      aspect: null,
      evidenceIds: [...(position.evidence_ids ?? [])],
      acceptance: position.acceptance,
      quality: position.quality,
      argument: null,
      targetKey: resolved.key,
      targetLabel: resolved.label,
    };
  });
}

/** Build the reply forest for one snapshot. Roots are positions whose edge
 *  points at the Issue (or whose target cannot be resolved). A position is
 *  placed under its first resolved target; additional targets are kept as
 *  `extraEdges` so a DAG node is never rendered twice. */
export function buildDebateTree(snapshot: ApopsisLiveSnapshot): DebateTree {
  const positions = [...(snapshot.positions ?? [])]
    .sort((left, right) => left.turn_index - right.turn_index);
  const positionByKey = new Map(
    positions.map(position => [position.key, position]));
  const positionByTurn = new Map(
    positions.map(position => [position.turn_index, position]));

  const outgoing = new Map<string, DebateEdge[]>();
  for (const argument of snapshot.arguments ?? []) {
    if (!argument.from_position
        || !positionByKey.has(argument.from_position)) {
      continue;
    }
    const edge = makeEdge(argument, positionByKey, positionByTurn);
    const list = outgoing.get(argument.from_position) ?? [];
    list.push(edge);
    outgoing.set(argument.from_position, list);
  }

  const nodes = new Map<string, DebateNode>(
    positions.map(position => [position.key, {
      key: position.key,
      turnIndex: position.turn_index,
      position,
      incoming: null,
      children: [],
      extraEdges: [],
      depth: -1,
      cycle: false,
    }]));
  const roots: DebateNode[] = [];
  const childrenOf = new Map<string, DebateNode[]>();
  const unresolved = new Set<string>();
  let edgeCount = 0;

  for (const position of positions) {
    const node = nodes.get(position.key);
    if (!node) continue;
    let edges = outgoing.get(position.key) ?? [];
    if (edges.length === 0) {
      edges = synthesizedEdges(position, positionByKey, positionByTurn);
    }
    edgeCount += edges.length;
    const primary = edges.find(
      edge => edge.targetKey !== null
        && positionByKey.has(edge.targetKey)) ?? edges[0] ?? null;
    node.incoming = primary;
    if (primary) {
      if (primary.targetKey && positionByKey.has(primary.targetKey)) {
        const siblings = childrenOf.get(primary.targetKey) ?? [];
        siblings.push(node);
        childrenOf.set(primary.targetKey, siblings);
      } else {
        if (primary.targetKey) unresolved.add(primary.targetKey);
        else if (primary.targetLabel && primary.targetLabel !== 'issue') {
          unresolved.add(primary.targetLabel);
        }
        roots.push(node);
      }
      node.extraEdges = edges.filter(edge => edge !== primary);
      for (const extra of node.extraEdges) {
        if (extra.targetKey && !positionByKey.has(extra.targetKey)) {
          unresolved.add(extra.targetKey);
        } else if (!extra.targetKey && extra.targetLabel !== 'issue') {
          unresolved.add(extra.targetLabel);
        }
      }
    } else {
      roots.push(node);
    }
  }

  for (const [parentKey, children] of childrenOf) {
    const parent = nodes.get(parentKey);
    if (!parent) continue;
    children.sort((left, right) => left.turnIndex - right.turnIndex);
    parent.children = children;
  }

  const visited = new Set<string>();
  const path: string[] = [];
  const onPath = new Set<string>();
  const cycleNodes = new Set<string>();
  let maxDepth = 0;

  function markCycle(startKey: string): void {
    const start = path.indexOf(startKey);
    const members = start < 0 ? [startKey] : path.slice(start);
    for (const key of members) {
      cycleNodes.add(key);
      const cycleNode = nodes.get(key);
      if (cycleNode) cycleNode.cycle = true;
    }
  }

  function walk(node: DebateNode, depth: number): void {
    if (onPath.has(node.key)) {
      markCycle(node.key);
      return;
    }
    if (visited.has(node.key)) return;
    visited.add(node.key);
    node.depth = depth;
    maxDepth = Math.max(maxDepth, depth);
    path.push(node.key);
    onPath.add(node.key);
    for (const child of node.children) {
      walk(child, depth + 1);
    }
    onPath.delete(node.key);
    path.pop();
  }

  roots.sort((left, right) => left.turnIndex - right.turnIndex);
  for (const root of roots) {
    if (!visited.has(root.key)) walk(root, 0);
  }

  // A pure cycle has no root. Surface one node from each remaining component
  // so the conversation is never silently dropped from the overview.
  for (const position of positions) {
    const node = nodes.get(position.key);
    if (!node || visited.has(node.key)) continue;
    node.cycle = true;
    roots.push(node);
    walk(node, 0);
  }
  roots.sort((left, right) => left.turnIndex - right.turnIndex);

  return {
    roots,
    nodes: positions.map(position => nodes.get(position.key)!),
    byKey: nodes,
    stats: {
      positions: positions.length,
      edges: edgeCount,
      roots: roots.length,
      maxDepth,
      cycles: cycleNodes.size,
      unresolved: [...unresolved].sort(),
    },
  };
}

/** True when the position received no observer votes and has no score. */
export function isUnvotedPosition(position: ApopsisLivePosition): boolean {
  return position.status === 'unvoted'
    || (typeof position.vote_count === 'number' && position.vote_count === 0);
}

/** Vote counts for one position, falling back to the raw vote list when the
 *  snapshot's local analysis did not pre-aggregate them. */
export function votesForNode(
  snapshot: ApopsisLiveSnapshot,
  node: DebateNode,
): DebateVoteSummary {
  const stored = node.position.votes;
  if (stored && (stored.accept + stored.reject + stored.abstain) > 0) {
    return {
      accept: stored.accept,
      reject: stored.reject,
      abstain: stored.abstain,
    };
  }
  const summary: DebateVoteSummary = { accept: 0, reject: 0, abstain: 0 };
  for (const vote of snapshot.votes ?? []) {
    if (vote.turn_index !== node.turnIndex) continue;
    const value = String(vote.vote ?? vote.stance ?? '');
    if (value === 'accept') summary.accept += 1;
    else if (value === 'reject') summary.reject += 1;
    else if (value === 'abstain') summary.abstain += 1;
  }
  return summary;
}

/** Votes that name this specific outgoing argument. */
export function votesForEdge(
  snapshot: ApopsisLiveSnapshot,
  edge: DebateEdge,
): DebateVoteSummary {
  const summary: DebateVoteSummary = { accept: 0, reject: 0, abstain: 0 };
  const key = edge.argument?.key;
  if (!key) return summary;
  for (const vote of snapshot.votes ?? []) {
    if (!(vote.argument_keys ?? []).includes(key)) continue;
    const value = String(vote.vote ?? vote.stance ?? '');
    if (value === 'accept') summary.accept += 1;
    else if (value === 'reject') summary.reject += 1;
    else if (value === 'abstain') summary.abstain += 1;
  }
  return summary;
}

/** The stance clusters for one turn, from the position or the snapshot. */
export function stanceClustersForNode(
  snapshot: ApopsisLiveSnapshot,
  node: DebateNode,
): Record<string, string[]> {
  const local = node.position.stance_clusters;
  if (local && typeof local === 'object') {
    return local as Record<string, string[]>;
  }
  return snapshot.stance_clusters?.[String(node.turnIndex)] ?? {};
}

/** Every aspect this node participates in, for the aspect filter. */
export function aspectsForNode(node: DebateNode): string[] {
  const aspects = new Set<string>(Object.keys(node.position.aspects ?? {}));
  if (node.incoming?.aspect) aspects.add(node.incoming.aspect);
  return [...aspects];
}
