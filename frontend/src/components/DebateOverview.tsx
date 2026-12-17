/** A log's debate at a glance: summary, reply tree, filters and inspector.
 *
 * The snapshot already carries the graph; this component renders it without
 * changing any score. It is used by the experiment log browser for logs whose
 * frontmatter names an `apopsis_snapshot.json`; the live monitor keeps its
 * own compact Apopsis pane. */

import { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  ChevronDown,
  ChevronRight,
  ChevronsDownUp,
  ChevronsUpDown,
  Clock,
  Database,
  FileText,
  GitBranch,
  MessageSquare,
  Search,
  SlidersHorizontal,
} from 'lucide-react';

import type {
  ApopsisLiveMetric,
  ApopsisLiveSnapshot,
  ExperimentLogDetail,
  MemorySearchTrace,
} from '../api';
import ApopsisAspectTable from './ApopsisAspectTable';
import ApopsisScoreChart from './ApopsisScoreChart';
import ApopsisStanceClusters from './ApopsisStanceClusters';
import { formatApopsisMean, formatApopsisScore } from './apopsisFormat';
import { APOPSIS_PANEL_CSS, AspectTag } from './apopsisUi';
import MemoryTraceCell from './MemoryTraceCell';
import {
  aspectsForNode,
  buildDebateTree,
  debateEdgeLabel,
  isUnvotedPosition,
  stanceClustersForNode,
  votesForEdge,
  votesForNode,
  type DebateEdge,
  type DebateEdgeKind,
  type DebateNode,
  type DebateVoteSummary,
} from './debateTree';

export interface DebateOverviewProps {
  detail: ExperimentLogDetail;
  snapshot: ApopsisLiveSnapshot;
}

interface RenderNode extends DebateNode {
  children: RenderNode[];
  /** True when the node is shown only because a descendant matched a filter. */
  contextOnly: boolean;
}

const EDGE_TONE: Record<DebateEdgeKind, string> = {
  supports: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200',
  objectsTo: 'border-rose-500/40 bg-rose-500/10 text-rose-200',
  respondsTo: 'border-sky-500/40 bg-sky-500/10 text-sky-200',
  endorses: 'border-amber-500/40 bg-amber-500/10 text-amber-200',
  reframe: 'border-violet-500/40 bg-violet-500/10 text-violet-200',
  unknown: 'border-slate-600 bg-slate-900 text-slate-300',
};

const STATUS_TONE: Record<string, string> = {
  complete: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200',
  cancelled: 'border-amber-500/40 bg-amber-500/10 text-amber-200',
  failed: 'border-red-500/40 bg-red-500/10 text-red-200',
};

const EDGE_KINDS: DebateEdgeKind[] = [
  'supports', 'objectsTo', 'respondsTo', 'endorses', 'reframe', 'unknown',
];

function speakerOf(node: DebateNode): string {
  return String(
    node.position.speaker
    || node.position.label
    || node.position.agent_id
    || 'speaker');
}

function claimOf(node: DebateNode): string {
  return String(node.position.claim || 'Position claim not reported.');
}

function nodeText(node: DebateNode): string {
  return [
    node.position.claim,
    node.position.speaker,
    node.position.label,
    node.position.agent_id,
    node.position.move,
    node.position.target_concept,
    node.incoming?.label,
    node.key,
  ]
    .filter(Boolean)
    .join(' ')
    .toLowerCase();
}

function countNodes(nodes: RenderNode[]): number {
  return nodes.reduce(
    (total, node) => total + 1 + countNodes(node.children), 0);
}

function voteTone(value: string | undefined): string {
  if (value === 'accept' || value === 'support') return 'text-emerald-300';
  if (value === 'reject' || value === 'conflict') return 'text-rose-300';
  return 'text-slate-400';
}

function metricValue(metric: ApopsisLiveMetric): string {
  if (!metric.ok) return metric.error ?? '—';
  const row = metric.rows[0] ?? [];
  for (const value of row) {
    if (typeof value === 'number' && Number.isFinite(value)) {
      return value.toFixed(3);
    }
    if (typeof value === 'string'
        && /^-?\d+(?:\.\d+)?$/.test(value.trim())) {
      return value.trim();
    }
  }
  return '—';
}

function Kpi({
  label,
  value,
  note,
}: {
  label: string;
  value: string;
  note?: string;
}) {
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2">
      <span className="block text-[8px] font-mono uppercase tracking-wider text-slate-500">
        {label}
      </span>
      <span className="mt-0.5 block truncate text-sm font-semibold text-slate-100">
        {value}
      </span>
      {note && (
        <span className="block truncate text-[8px] font-mono text-slate-500">
          {note}
        </span>
      )}
    </div>
  );
}

function EdgeBadge({ edge }: { edge: DebateEdge }) {
  return (
    <span
      data-debate-edge={edge.kind}
      className={`rounded-full border px-1.5 py-0.5 text-[8px] font-mono uppercase tracking-wide ${
        EDGE_TONE[edge.kind]
      }`}
    >
      {edge.label}
    </span>
  );
}

function VoteStrip({ summary }: { summary: DebateVoteSummary }) {
  return (
    <span className="inline-flex items-center gap-1 font-mono text-[8px]">
      <span className="text-emerald-300">A {summary.accept}</span>
      <span className="text-rose-300">R {summary.reject}</span>
      <span className="text-slate-400">Ab {summary.abstain}</span>
    </span>
  );
}

function ScoreBox({
  label,
  value,
  tone,
}: {
  label: string;
  value: string;
  tone: string;
}) {
  return (
    <div className="rounded-md border border-slate-800 bg-slate-900/60 px-2 py-1">
      <span className="block text-[8px] font-mono uppercase tracking-wider text-slate-500">
        {label}
      </span>
      <span className={`text-xs font-semibold ${tone}`}>{value}</span>
    </div>
  );
}

function DebateTreeNode({
  node,
  snapshot,
  selectedKey,
  collapsed,
  filtersActive,
  onSelect,
  onToggle,
}: {
  node: RenderNode;
  snapshot: ApopsisLiveSnapshot;
  selectedKey: string | null;
  collapsed: Set<string>;
  filtersActive: boolean;
  onSelect: (key: string) => void;
  onToggle: (key: string) => void;
}) {
  const hasChildren = node.children.length > 0;
  const isCollapsed = !filtersActive && collapsed.has(node.key);
  const selected = selectedKey === node.key;
  const summary = votesForNode(snapshot, node);
  const unvoted = isUnvotedPosition(node.position);
  const indent = Math.min(node.depth, 8) * 12;
  return (
    <div
      data-debate-node={node.key}
      data-turn={node.turnIndex}
      data-edge-kind={node.incoming?.kind ?? 'root'}
      data-cycle={node.cycle ? 'true' : undefined}
      data-context-only={node.contextOnly ? 'true' : undefined}
    >
      <div
        className={`flex items-start gap-1 rounded-lg border p-1.5 transition-colors ${
          selected
            ? 'border-cyan-400/60 bg-cyan-500/10'
            : 'border-slate-800 bg-slate-900/50 hover:border-slate-700'
        } ${node.contextOnly ? 'opacity-60' : ''} ${
          node.cycle ? 'border-amber-500/40' : ''
        }`}
        style={{ marginLeft: indent }}
      >
        <button
          type="button"
          onClick={() => onToggle(node.key)}
          disabled={!hasChildren}
          aria-label={
            hasChildren
              ? `${isCollapsed ? 'Expand' : 'Collapse'} turn ${node.turnIndex}`
              : `Turn ${node.turnIndex}`
          }
          className="mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded text-slate-500 disabled:cursor-default"
        >
          {hasChildren ? (
            isCollapsed ? (
              <ChevronRight className="h-3 w-3" />
            ) : (
              <ChevronDown className="h-3 w-3" />
            )
          ) : (
            <span className="h-1.5 w-1.5 rounded-full bg-slate-600" />
          )}
        </button>
        <button
          type="button"
          onClick={() => onSelect(node.key)}
          aria-pressed={selected}
          className="min-w-0 flex-1 text-left"
        >
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="rounded border border-fuchsia-500/30 bg-fuchsia-500/10 px-1 py-0.5 text-[8px] font-mono uppercase tracking-wider text-fuchsia-200">
              #{node.turnIndex}
            </span>
            <span className="truncate text-[11px] font-semibold text-slate-100">
              {speakerOf(node)}
            </span>
            <span className="text-[9px] font-mono text-slate-500">
              {node.position.move || 'turn'}
            </span>
            {node.incoming && <EdgeBadge edge={node.incoming} />}
            {node.cycle && (
              <span className="rounded-full border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 text-[8px] font-mono text-amber-200">
                cycle
              </span>
            )}
            <span className="ml-auto flex items-center gap-1.5 font-mono text-[9px]">
              <span
                data-debate-acceptance={formatApopsisScore(
                  node.position.acceptance)}
                className="text-cyan-200"
              >
                A {formatApopsisScore(node.position.acceptance)}
              </span>
              <span
                data-debate-quality={formatApopsisScore(
                  node.position.quality)}
                className="text-orange-200"
              >
                Q {formatApopsisScore(node.position.quality)}
              </span>
            </span>
          </div>
          <p className="mt-1 line-clamp-2 text-[10px] leading-snug text-slate-300">
            {claimOf(node)}
          </p>
          <div className="mt-1 flex flex-wrap items-center gap-1.5">
            {node.incoming?.aspect && (
              <AspectTag aspect={node.incoming.aspect} />
            )}
            {(node.position.evidence_ids?.length ?? 0) > 0 && (
              <span className="rounded-full border border-teal-500/30 bg-teal-500/10 px-1.5 py-0.5 text-[8px] font-mono text-teal-200">
                {node.position.evidence_ids?.length} evidence
              </span>
            )}
            {unvoted ? (
              <span
                data-debate-vote-status="unvoted"
                className="rounded-full border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-[8px] font-mono text-slate-500"
              >
                no votes
              </span>
            ) : (
              <VoteStrip summary={summary} />
            )}
            {hasChildren && (
              <span className="text-[8px] font-mono text-slate-500">
                {node.children.length}{' '}
                {node.children.length === 1 ? 'reply' : 'replies'}
              </span>
            )}
            {node.extraEdges.length > 0 && (
              <span
                title={node.extraEdges
                  .map(edge => `${edge.label} ${edge.targetLabel}`)
                  .join('\n')}
                className="text-[8px] font-mono text-amber-300/80"
              >
                also {node.extraEdges.map(edge => edge.label).join(', ')}
              </span>
            )}
          </div>
        </button>
      </div>
      {hasChildren && !isCollapsed && (
        <div
          className="border-l border-slate-800/60 pl-1"
          style={{ marginLeft: indent + 12 }}
        >
          {node.children.map(child => (
            <DebateTreeNode
              key={child.key}
              node={child}
              snapshot={snapshot}
              selectedKey={selectedKey}
              collapsed={collapsed}
              filtersActive={filtersActive}
              onSelect={onSelect}
              onToggle={onToggle}
            />
          ))}
        </div>
      )}
    </div>
  );
}

function Inspector({
  node,
  snapshot,
  labels,
  memoryRows,
}: {
  node: DebateNode | null;
  snapshot: ApopsisLiveSnapshot;
  labels: Map<string, string>;
  memoryRows: Array<{ trace: MemorySearchTrace }>;
}) {
  if (!node) {
    return (
      <div
        id="debate-inspector"
        className="rounded-lg border border-dashed border-slate-800 px-2 py-3 text-center text-[10px] text-slate-500"
      >
        Select a turn to inspect its claim, votes and evidence.
      </div>
    );
  }
  const votes = (snapshot.votes ?? [])
    .filter(vote => vote.turn_index === node.turnIndex)
    .sort((left, right) => (
      String(left.agent_id).localeCompare(String(right.agent_id))));
  const clusters = stanceClustersForNode(snapshot, node);
  const aspects = Object.entries(node.position.aspects ?? {});
  const evidence = node.position.evidence_ids ?? [];
  const edgeVotes = node.incoming ? votesForEdge(snapshot, node.incoming) : null;
  return (
    <div
      id="debate-inspector"
      data-debate-selected={node.key}
      className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5"
    >
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="text-[8px] font-mono uppercase tracking-wider text-slate-500">
          inspector
        </span>
        <span className="rounded border border-fuchsia-500/30 bg-fuchsia-500/10 px-1 py-0.5 text-[8px] font-mono text-fuchsia-200">
          turn {node.turnIndex}
        </span>
        <span className="text-[10px] font-semibold text-slate-100">
          {speakerOf(node)}
        </span>
      </div>
      <p className="mt-0.5 text-[9px] font-mono text-slate-500">
        {node.position.move || 'turn'} →{' '}
        {node.position.target_concept || 'concept'}
      </p>
      <p className="mt-1.5 whitespace-pre-wrap text-[11px] leading-relaxed text-slate-200">
        {claimOf(node)}
      </p>

      <div className="mt-2 grid grid-cols-2 gap-1">
        <ScoreBox
          label="acceptance"
          value={formatApopsisScore(node.position.acceptance)}
          tone="text-cyan-200"
        />
        <ScoreBox
          label="quality"
          value={formatApopsisScore(node.position.quality)}
          tone="text-orange-200"
        />
      </div>
      {isUnvotedPosition(node.position) && (
        <p
          data-debate-vote-status="unvoted"
          className="mt-1 text-[8px] font-mono text-slate-500"
        >
          no votes — unvoted turns are excluded from mean/median rollups
        </p>
      )}

      {node.incoming && (
        <div className="mt-2 rounded-md border border-slate-800 bg-slate-900/60 px-2 py-1">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[8px] font-mono uppercase tracking-wider text-slate-500">
              edge
            </span>
            <EdgeBadge edge={node.incoming} />
            <span className="text-[9px] font-mono text-slate-400">
              → {node.incoming.targetLabel}
            </span>
            <AspectTag aspect={node.incoming.aspect} />
          </div>
          {edgeVotes && (
            <div className="mt-1">
              <VoteStrip summary={edgeVotes} />
            </div>
          )}
        </div>
      )}

      {aspects.length > 0 && (
        <div className="mt-2 overflow-x-auto">
          <p className="text-[8px] font-mono uppercase tracking-wider text-slate-500">
            aspects
          </p>
          <table className="mt-1 w-full border-collapse text-left text-[9px] font-mono">
            <thead>
              <tr className="text-slate-500">
                <th className="py-0.5 pr-2 font-normal">aspect</th>
                <th className="py-0.5 pr-2 font-normal">dlg</th>
                <th className="py-0.5 font-normal">cng</th>
              </tr>
            </thead>
            <tbody>
              {aspects.map(([aspect, scores]) => (
                <tr
                  key={aspect}
                  className="border-t border-slate-800/70 text-slate-300"
                >
                  <td className="py-0.5 pr-2 text-slate-200">{aspect}</td>
                  <td className="py-0.5 pr-2">
                    {formatApopsisScore(scores?.dlg)}
                  </td>
                  <td className="py-0.5">
                    {formatApopsisScore(scores?.cng)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {votes.length > 0 && (
        <div className="mt-2">
          <p className="flex items-center gap-1 text-[8px] font-mono uppercase tracking-wider text-slate-500">
            <MessageSquare className="h-2.5 w-2.5" />
            observer votes
          </p>
          <ul className="mt-1 space-y-0.5 text-[9px] font-mono">
            {votes.map(vote => (
              <li
                key={vote.key}
                data-debate-vote={vote.vote ?? vote.stance ?? ''}
                className="flex flex-wrap items-center gap-1 text-slate-400"
              >
                <span className="text-slate-300">
                  {labels.get(vote.agent_id) ?? vote.agent_id}
                </span>
                <span className={voteTone(vote.vote ?? vote.stance)}>
                  {vote.vote ?? vote.stance ?? 'vote'}
                </span>
                <AspectTag aspect={vote.aspect} />
              </li>
            ))}
          </ul>
        </div>
      )}

      {Object.keys(clusters).length > 0 && (
        <div className="mt-2">
          <p className="text-[8px] font-mono uppercase tracking-wider text-slate-500">
            stance clusters
          </p>
          <div className="mt-1 flex flex-wrap gap-1">
            {Object.entries(clusters).map(([stance, agents]) => (
              <span
                key={stance}
                className="rounded-full border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-[8px] font-mono text-slate-300"
              >
                {stance} {agents.length}
                {agents.length > 0 && (
                  <span className="text-slate-500">
                    {' · '}
                    {agents
                      .map(agent => labels.get(agent) ?? agent)
                      .join(', ')}
                  </span>
                )}
              </span>
            ))}
          </div>
        </div>
      )}

      {evidence.length > 0 && (
        <div className="mt-2">
          <p className="text-[8px] font-mono uppercase tracking-wider text-slate-500">
            evidence
          </p>
          <div className="mt-1 flex flex-wrap gap-1">
            {evidence.map(id => (
              <span
                key={id}
                className="rounded-full border border-teal-500/30 bg-teal-500/10 px-1.5 py-0.5 text-[8px] font-mono text-teal-200"
              >
                {id}
              </span>
            ))}
          </div>
        </div>
      )}

      {memoryRows.length > 0 && (
        <div className="mt-2">
          <p className="flex items-center gap-1 text-[8px] font-mono uppercase tracking-wider text-slate-500">
            <Database className="h-2.5 w-2.5" />
            memory trace
          </p>
          <MemoryTraceCell traces={memoryRows.map(row => row.trace)} />
        </div>
      )}
    </div>
  );
}

export default function DebateOverview({
  detail,
  snapshot,
}: DebateOverviewProps) {
  const tree = useMemo(() => buildDebateTree(snapshot), [snapshot]);
  const run = (detail.runs ?? []).find(
    row => detail.experiment_id && row.run_id === detail.experiment_id,
  ) ?? detail.runs?.[0] ?? null;
  const issue = snapshot.issue.label || 'Debate';
  const labels = useMemo(() => new Map(
    (snapshot.roster.agents ?? []).map(agent => [
      agent.agent_id,
      agent.label || agent.agent_id,
    ]),
  ), [snapshot.roster.agents]);
  const speakers = useMemo(() => {
    const values = new Set<string>();
    for (const node of tree.nodes) values.add(speakerOf(node));
    return [...values].sort((left, right) => left.localeCompare(right));
  }, [tree]);
  const aspects = useMemo(() => {
    const values = new Set<string>();
    for (const node of tree.nodes) {
      for (const aspect of aspectsForNode(node)) values.add(aspect);
    }
    return [...values].sort();
  }, [tree]);
  const scoreRows = useMemo(() => (
    [...snapshot.positions]
      .sort((left, right) => left.turn_index - right.turn_index)
      .map(position => ({
        index: position.turn_index,
        label: position.speaker
          || position.label
          || `Turn ${position.turn_index}`,
        acceptance: position.acceptance,
        quality: position.quality,
      }))
  ), [snapshot.positions]);
  const votedTurns = typeof snapshot.voted_turns === 'number'
    ? snapshot.voted_turns
    : snapshot.positions.filter(position => (
        position.status === 'voted'
        || (position.vote_count ?? 0) > 0)).length;
  const totalTurns = typeof snapshot.total_turns === 'number'
    ? snapshot.total_turns
    : snapshot.positions.length;
  const metricNames = Object.keys(snapshot.metrics ?? {});
  const warnings = [...new Set([
    ...(snapshot.warnings ?? []),
    ...(detail.debate?.warnings ?? []),
  ])];
  const snapshotSource = snapshot.source
    ?? detail.debate?.snapshot_source
    ?? 'local';
  const sourceLabel = snapshotSource === 'remote'
    ? 'remote Apopsis'
    : 'local s-mDiCE analysis';

  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [collapsed, setCollapsed] = useState<Set<string>>(() => new Set());
  const [query, setQuery] = useState('');
  const [speaker, setSpeaker] = useState('all');
  const [edgeKind, setEdgeKind] = useState<'all' | DebateEdgeKind>('all');
  const [aspect, setAspect] = useState('all');
  const filtersActive = query.trim().length > 0
    || speaker !== 'all'
    || edgeKind !== 'all'
    || aspect !== 'all';

  useEffect(() => {
    setSelectedKey(current => (
      current && tree.byKey.has(current)
        ? current
        : tree.roots[0]?.key ?? tree.nodes[0]?.key ?? null
    ));
    setCollapsed(new Set(
      tree.nodes.filter(node => node.depth >= 2).map(node => node.key)));
  }, [tree]);

  const matches = (node: DebateNode): boolean => {
    if (speaker !== 'all' && speakerOf(node) !== speaker) return false;
    if (edgeKind !== 'all' && node.incoming?.kind !== edgeKind) return false;
    if (aspect !== 'all' && !aspectsForNode(node).includes(aspect)) {
      return false;
    }
    const needle = query.trim().toLowerCase();
    if (needle && !nodeText(node).includes(needle)) return false;
    return true;
  };

  const visible = useMemo(() => {
    const visit = (node: DebateNode): RenderNode | null => {
      const children = node.children
        .map(visit)
        .filter((child): child is RenderNode => child !== null);
      const own = matches(node);
      if (!own && children.length === 0) return null;
      return {
        key: node.key,
        turnIndex: node.turnIndex,
        position: node.position,
        incoming: node.incoming,
        children,
        extraEdges: node.extraEdges,
        depth: node.depth,
        cycle: node.cycle,
        contextOnly: !own,
      };
    };
    return tree.roots
      .map(visit)
      .filter((node): node is RenderNode => node !== null);
    // `matches` reads the filter state; list it so the tree updates honestly.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tree, query, speaker, edgeKind, aspect]);

  const selected = selectedKey ? tree.byKey.get(selectedKey) ?? null : null;
  const memoryRows = useMemo(() => {
    if (!selected) return [];
    return (detail.memory ?? []).filter(entry => (
      entry.index === selected.turnIndex
      && (!run?.run_id || entry.run_id === run.run_id)
    ));
  }, [detail.memory, selected, run?.run_id]);

  const shown = countNodes(visible);
  const toggle = (key: string) => {
    setCollapsed(previous => {
      const next = new Set(previous);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };
  const expandAll = () => setCollapsed(new Set());
  const collapseAll = () => setCollapsed(new Set(
    tree.nodes
      .filter(node => node.children.length > 0)
      .map(node => node.key)));

  return (
    <section
      id="debate-overview"
      data-debate-overview="true"
      className="apopsis-panel flex min-h-0 flex-1 flex-col gap-2 overflow-auto rounded-xl border border-slate-800 bg-slate-950/40 p-2 xl:overflow-hidden"
    >
      <style>{APOPSIS_PANEL_CSS}</style>
      <header className="border-b border-slate-800 pb-2">
        <div className="min-w-0">
          <span className="text-[9px] font-mono uppercase tracking-[0.2em] text-cyan-400/80">
            debate overview
          </span>
          <h3 className="mt-0.5 truncate text-sm font-bold text-slate-100">
            {issue}
          </h3>
          <p className="mt-0.5 flex flex-wrap items-center gap-1.5 font-mono text-[9px] text-slate-500">
            <GitBranch className="h-3 w-3" />
            <span className="truncate">{detail.path}</span>
            {run?.started_at && (
              <>
                <span>·</span>
                <Clock className="h-2.5 w-2.5" />
                <span>{run.started_at}</span>
              </>
            )}
            {run && (
              <span
                className={`rounded-full border px-1.5 py-0.5 text-[8px] uppercase ${
                  STATUS_TONE[run.status]
                  ?? 'border-slate-600 bg-slate-800 text-slate-300'
                }`}
              >
                {run.status}
              </span>
            )}
            <span>· {sourceLabel}</span>
          </p>
        </div>
        {snapshot.artifacts
          && Object.keys(snapshot.artifacts).length > 0 && (
          <div className="mt-1 flex flex-wrap items-center gap-1 text-[8px] font-mono text-slate-500">
            {Object.entries(snapshot.artifacts).map(([key, name]) => (
              <span
                key={key}
                className="flex items-center gap-0.5 rounded border border-slate-800 px-1 py-0.5"
              >
                <FileText className="h-2.5 w-2.5" />
                {key}: {name}
              </span>
            ))}
          </div>
        )}
      </header>

      <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3 xl:grid-cols-6">
        <Kpi
          label="acceptance mean"
          value={formatApopsisMean(snapshot.acceptance_mean)}
          note={`median ${formatApopsisMean(snapshot.acceptance_median)}`}
        />
        <Kpi
          label="quality mean"
          value={formatApopsisMean(snapshot.quality_mean)}
          note={`median ${formatApopsisMean(snapshot.quality_median)}`}
        />
        <Kpi
          label="voted turns"
          value={`${votedTurns} / ${totalTurns}`}
          note={`scored ${
            typeof snapshot.scored_positions === 'number'
              ? snapshot.scored_positions
              : '—'
          }`}
        />
        <Kpi label="positions" value={String(tree.stats.positions)} />
        <Kpi
          label="roots / depth"
          value={`${tree.stats.roots} / ${tree.stats.maxDepth}`}
          note={`${tree.stats.edges} edges`}
        />
        <Kpi
          label="cast"
          value={String((snapshot.roster.agents ?? []).length)}
          note={`${(snapshot.roster.observers ?? []).length} observers`}
        />
      </div>

      {warnings.length > 0 && (
        <div className="space-y-0.5">
          {warnings.slice(0, 4).map(warning => (
            <p
              key={warning}
              data-debate-warning="true"
              className="flex items-start gap-1 text-[9px] text-amber-300/80"
            >
              <AlertCircle className="mt-0.5 h-2.5 w-2.5 shrink-0" />
              <span>{warning}</span>
            </p>
          ))}
          {warnings.length > 4 && (
            <p className="text-[9px] font-mono text-slate-500">
              +{warnings.length - 4} more warnings in the run
            </p>
          )}
        </div>
      )}

      {(tree.stats.cycles > 0 || tree.stats.unresolved.length > 0) && (
        <div className="space-y-0.5 text-[9px] font-mono text-amber-300/80">
          {tree.stats.cycles > 0 && (
            <p data-debate-cycle-warning="true">
              {tree.stats.cycles} turn
              {tree.stats.cycles === 1 ? '' : 's'} form a cycle; rendering
              stops at the repeated turn.
            </p>
          )}
          {tree.stats.unresolved.length > 0 && (
            <p data-debate-orphan-warning="true">
              {tree.stats.unresolved.length} edge target
              {tree.stats.unresolved.length === 1 ? '' : 's'} not found in
              this snapshot; shown as roots:{' '}
              {tree.stats.unresolved.slice(0, 3).join(', ')}
              {tree.stats.unresolved.length > 3 ? '…' : ''}
            </p>
          )}
        </div>
      )}

      <div className="flex flex-wrap items-center gap-1.5">
        <label className="flex items-center gap-1 rounded-md border border-slate-700 bg-slate-950 px-1.5 py-1">
          <Search className="h-3 w-3 text-slate-500" />
          <input
            id="debate-search"
            type="search"
            value={query}
            onChange={event => setQuery(event.target.value)}
            placeholder="Search claims, speakers…"
            aria-label="Search debate turns"
            className="w-36 bg-transparent font-mono text-[10px] text-slate-200 outline-none placeholder:text-slate-600"
          />
        </label>
        <select
          id="debate-speaker-filter"
          value={speaker}
          onChange={event => setSpeaker(event.target.value)}
          aria-label="Filter by speaker"
          className="rounded-md border border-slate-700 bg-slate-950 px-1.5 py-1 font-mono text-[10px] text-slate-300"
        >
          <option value="all">all speakers</option>
          {speakers.map(value => (
            <option key={value} value={value}>{value}</option>
          ))}
        </select>
        <select
          id="debate-edge-filter"
          value={edgeKind}
          onChange={event => setEdgeKind(
            event.target.value as 'all' | DebateEdgeKind)}
          aria-label="Filter by edge kind"
          className="rounded-md border border-slate-700 bg-slate-950 px-1.5 py-1 font-mono text-[10px] text-slate-300"
        >
          <option value="all">all edges</option>
          {EDGE_KINDS.map(kind => (
            <option key={kind} value={kind}>{debateEdgeLabel(kind)}</option>
          ))}
        </select>
        <select
          id="debate-aspect-filter"
          value={aspect}
          onChange={event => setAspect(event.target.value)}
          aria-label="Filter by aspect"
          className="rounded-md border border-slate-700 bg-slate-950 px-1.5 py-1 font-mono text-[10px] text-slate-300"
        >
          <option value="all">all aspects</option>
          {aspects.map(value => (
            <option key={value} value={value}>{value}</option>
          ))}
        </select>
        <button
          type="button"
          id="debate-expand-all"
          onClick={expandAll}
          className="flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-1.5 py-1 text-[9px] font-semibold text-slate-300 hover:bg-slate-800 cursor-pointer"
        >
          <ChevronsUpDown className="h-3 w-3" />
          Expand
        </button>
        <button
          type="button"
          id="debate-collapse-all"
          onClick={collapseAll}
          className="flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-1.5 py-1 text-[9px] font-semibold text-slate-300 hover:bg-slate-800 cursor-pointer"
        >
          <ChevronsDownUp className="h-3 w-3" />
          Collapse
        </button>
        <span className="ml-auto flex items-center gap-1 font-mono text-[9px] text-slate-500">
          <SlidersHorizontal className="h-3 w-3" />
          {shown} / {tree.stats.positions} turns
        </span>
      </div>

      <div className="flex min-h-0 flex-1 flex-col gap-2 xl:grid xl:grid-cols-[minmax(0,1fr)_340px] xl:overflow-hidden">
        <div
          id="debate-tree"
          className="min-h-[220px] overflow-visible rounded-lg border border-slate-800 bg-slate-950/70 p-1.5 xl:min-h-0 xl:overflow-auto"
        >
          {visible.length === 0 ? (
            <p className="px-2 py-4 text-center text-[10px] text-slate-500">
              No turns match the current filters.
            </p>
          ) : (
            <>
              <div
                data-debate-issue={snapshot.issue.key}
                className="mb-1 flex flex-wrap items-center gap-1.5 rounded-md border border-cyan-900/40 bg-cyan-950/20 px-2 py-1"
              >
                <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1 py-0.5 text-[8px] font-mono uppercase tracking-wider text-cyan-200">
                  issue
                </span>
                <span className="truncate text-[10px] text-slate-200">
                  {issue}
                </span>
                <span className="ml-auto text-[8px] font-mono text-slate-500">
                  {tree.stats.roots} roots
                </span>
              </div>
              {visible.map(node => (
                <DebateTreeNode
                  key={node.key}
                  node={node}
                  snapshot={snapshot}
                  selectedKey={selectedKey}
                  collapsed={collapsed}
                  filtersActive={filtersActive}
                  onSelect={setSelectedKey}
                  onToggle={toggle}
                />
              ))}
            </>
          )}
        </div>

        <aside
          id="debate-overview-rail"
          className="min-h-0 space-y-2 xl:min-h-0 xl:overflow-auto"
        >
          <Inspector
            node={selected}
            snapshot={snapshot}
            labels={labels}
            memoryRows={memoryRows}
          />
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2">
            <p className="text-[8px] font-mono uppercase tracking-wider text-slate-500">
              per-turn scores
            </p>
            {scoreRows.length <= 16 ? (
              <ApopsisScoreChart rows={scoreRows} />
            ) : (
              <p className="mt-1 text-[9px] font-mono text-slate-500">
                {scoreRows.length} turns — each node carries its own score;
                the inspector has the exact numbers.
              </p>
            )}
          </div>
          <ApopsisAspectTable
            breakdown={snapshot.aspect_breakdown}
            nodes={[...snapshot.positions, ...snapshot.arguments]}
          />
          <ApopsisStanceClusters
            clusters={snapshot.stance_clusters}
            labels={labels}
          />
          {metricNames.length > 0 && (
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2">
              <p className="text-[8px] font-mono uppercase tracking-wider text-slate-500">
                discourse metrics
              </p>
              <div className="mt-1 grid grid-cols-2 gap-1">
                {metricNames.map(name => (
                  <div
                    key={name}
                    className="rounded border border-slate-800 bg-slate-900/60 px-1.5 py-1"
                  >
                    <p className="text-[8px] font-mono uppercase text-slate-500">
                      {name}
                    </p>
                    <p className="text-[11px] font-semibold text-slate-200">
                      {metricValue(snapshot.metrics[name])}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}
        </aside>
      </div>
    </section>
  );
}
