import { Fragment, useEffect, useState } from 'react';
import {
  Eye,
  FlaskConical,
  FolderOpen,
  LayoutGrid,
  Network,
  Play,
  RefreshCw,
  Sparkles,
} from 'lucide-react';
import type {
  CreateNetworkExperimentRequest,
  ExperimentAgentSummary,
  ExperimentNetworkSummary,
  ExperimentPreview,
  ExperimentScenarioSummary,
  ExperimentSchemaAgent,
  ExperimentSchemaSummary,
  TopologyDemoSummary,
  TopologyDefaults,
} from '../api';

export interface CreateScenarioRequest {
  topic: string;
  schema: string;
  cast: string[];
  max_chars: number;
}

export interface ScenarioResult {
  ok: boolean;
  path?: string;
  error?: string;
}

interface Props {
  scenarios: ExperimentScenarioSummary[];
  schemas: ExperimentSchemaSummary[];
  networks: ExperimentNetworkSummary[];
  topologies: TopologyDemoSummary[];
  topologyDefaults: TopologyDefaults | null;
  /** Start on the scenario-creation form when the console was launched from
   *  a schema canvas. */
  initialMode?: 'existing' | 'new';
  /** Prefill from the retrieval workbench handoff. */
  initialTopic?: string;
  initialCast?: string[];
  /** The cast implied by the selected schema canvas. */
  schemaCast?: ExperimentSchemaAgent[];
  schemaCastError?: string | null;
  schemaClosedLoop?: boolean;
  isLoadingSchema?: boolean;
  /** Re-read scenarios and schemas from the vault. */
  onRefreshOptions?: () => void;
  isRefreshingOptions?: boolean;
  agents: ExperimentAgentSummary[];
  scenarioPath: string;
  schemaPath: string;
  maxChars: number;
  /** Slow System 2 (DeepThought) is on by default for deliberation. */
  deepThought: boolean;
  thinkingTier: 'auto' | 'standard' | 'deliberative';
  /** The explicit fatigue ablation; off means System 2 is enforced. */
  allowSystem1Fatigue: boolean;
  /** Administer the pre/post attitude instrument around the run. */
  measureAttitudes: boolean;
  preview: ExperimentPreview | null;
  isPreviewing: boolean;
  error: string | null;
  overviewPath: string | null;
  isCreatingOverview: boolean;
  overviewError: string | null;
  onChange: (next: {
    scenarioPath?: string;
    schemaPath?: string;
    maxChars?: number;
    deepThought?: boolean;
    thinkingTier?: 'auto' | 'standard' | 'deliberative';
    allowSystem1Fatigue?: boolean;
    measureAttitudes?: boolean;
  }) => void;
  onInitiate: () => void;
  onCreateOverview: () => void;
  onCreateScenario: (request: CreateScenarioRequest) => Promise<ScenarioResult>;
  onBindAgent: (agentId: string, schema: string) => Promise<ScenarioResult>;
  /** Load one small-world run into the RDF Topology view. */
  onOpenNetworkRdf?: (experimentId: string) => void;
  /** Open one small-world run's authored Network.canvas. */
  onOpenNetworkCanvas?: (canvasPath: string) => void;
  /** Generate a topology run from the filled-in form. */
  onGenerateTopology?: (request: CreateNetworkExperimentRequest) =>
    Promise<ScenarioResult & { experiment_id?: string }>;
  /** Keep the one-lap scenario select in sync with the topology demo. */
  onScenarioChange?: (path: string) => void;
  /** Show the vault's scenario folder in the host's file manager. */
  onRevealScenarios?: () => void;
  /** Show the vault's schema-canvas folder in the host's file manager. */
  onRevealSchemas?: () => void;
  disabled: boolean;
}

const chip =
  'inline-flex items-center rounded-full border border-slate-700 bg-slate-900 ' +
  'px-2 py-0.5 font-mono text-[10px] text-slate-300';

const selectClass =
  'rounded-md border border-slate-700 bg-slate-900 px-2 py-1.5 text-xs ' +
  'font-normal normal-case tracking-normal text-slate-100';

const inputClass =
  'rounded-md border border-slate-700 bg-slate-900 px-2 py-1.5 text-xs ' +
  'font-normal normal-case tracking-normal text-slate-100';

/** Pick the scenario and schema, show the pass chain, and launch one lap.
 *
 * The launcher owns no selection state — every choice is lifted to the
 * console, so a tab switch or a preview refresh never loses the selection.
 * Only the New-experiment form (topic, cast, target schema) lives here, and
 * a successful create lifts the new note's path up and returns to the
 * Existing mode so the validator previews exactly what will run. */
export default function ExperimentLauncher({
  scenarios,
  schemas,
  networks,
  topologies,
  topologyDefaults,
  initialMode = 'existing',
  initialTopic,
  initialCast,
  schemaCast = [],
  schemaCastError = null,
  schemaClosedLoop = false,
  isLoadingSchema = false,
  onRefreshOptions,
  isRefreshingOptions = false,
  agents,
  scenarioPath,
  schemaPath,
  maxChars,
  deepThought,
  thinkingTier,
  allowSystem1Fatigue,
  measureAttitudes,
  preview,
  isPreviewing,
  error,
  overviewPath,
  isCreatingOverview,
  overviewError,
  onChange,
  onInitiate,
  onCreateOverview,
  onCreateScenario,
  onBindAgent,
  onOpenNetworkRdf,
  onOpenNetworkCanvas,
  onGenerateTopology,
  onScenarioChange,
  onRevealScenarios,
  onRevealSchemas,
  disabled,
}: Props) {
  const turns = preview?.turns ?? [];
  const [mode, setMode] = useState<'existing' | 'new' | 'network'>(
    topologyDefaults ? 'network' : initialMode
  );
  const [topic, setTopic] = useState(initialTopic || '');
  const [cast, setCast] = useState<string[]>(initialCast || []);
  const initialCastKey = (initialCast || []).join('\u0000');
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);
  const [bindingIds, setBindingIds] = useState<string[]>([]);
  const [bindError, setBindError] = useState<string | null>(null);
  const [topologyName, setTopologyName] = useState('small_world');
  const [topoScenario, setTopoScenario] = useState('');
  const [topoAgents, setTopoAgents] = useState(16);
  const [topoSeed, setTopoSeed] = useState(42);
  const [topoRounds, setTopoRounds] = useState(3);
  const [topoSendProb, setTopoSendProb] = useState(0.5);
  const [topoSpyDegree, setTopoSpyDegree] = useState(2);
  const [topoSeedPassage, setTopoSeedPassage] = useState('');
  const [topoCanary, setTopoCanary] = useState('');
  const [topoK, setTopoK] = useState(4);
  const [topoRewire, setTopoRewire] = useState(0.15);
  const [topoM, setTopoM] = useState(2);
  const [topoClusters, setTopoClusters] = useState(2);
  const [topoIntra, setTopoIntra] = useState(0.75);
  const [topoInter, setTopoInter] = useState(0.05);
  const [topoGenerating, setTopoGenerating] = useState(false);
  const [topoError, setTopoError] = useState<string | null>(null);
  const [topoNotice, setTopoNotice] = useState<string | null>(null);

  const applyDemo = (demo: TopologyDefaults) => {
    setTopologyName(demo.topology);
    if (demo.scenario_path) {
      setTopoScenario(demo.scenario_path);
      onScenarioChange?.(demo.scenario_path);
    }
    setTopoAgents(demo.num_agents);
    setTopoSeed(demo.seed);
    setTopoRounds(demo.rounds);
    setTopoSendProb(demo.send_prob);
    setTopoSpyDegree(demo.spy_degree);
    setTopoSeedPassage(demo.seed_passage);
    setTopoCanary(demo.canary_phrase);
    setTopoK(Number(demo.params.k ?? 4));
    setTopoRewire(Number(demo.params.rewire_prob ?? 0.15));
    setTopoM(Number(demo.params.m_edges ?? 2));
    setTopoClusters(Number(demo.params.num_clusters ?? 2));
    setTopoIntra(Number(demo.params.intra_cluster_prob ?? 0.75));
    setTopoInter(Number(demo.params.inter_cluster_prob ?? 0.05));
  };

  useEffect(() => {
    if (initialTopic !== undefined) setTopic(initialTopic);
  }, [initialTopic]);

  useEffect(() => {
    if (initialCastKey) {
      setCast(initialCastKey.split('\u0000').filter(Boolean));
      setMode('new');
    }
  }, [initialCastKey]);

  // The schema is the authority for the cast: when its details arrive,
  // mirror them into the new-scenario form instead of asking the user to
  // re-select the same agents from the whole library.
  useEffect(() => {
    if (schemaCast.length === 0) return;
    setCast(schemaCast.map(agent => agent.agent_id));
  }, [schemaCast]);

  useEffect(() => {
    const fallback = topologies.find(demo => demo.topology === 'small_world')
      ?? topologies[0];
    const preferred = topologyDefaults
      ? topologies.find(demo => demo.topology === topologyDefaults.topology)
        ?? topologyDefaults
      : fallback;
    if (preferred) applyDemo(preferred);
    // ``applyDemo`` is intentionally not a dependency: it only sets fields
    // from the selected demo and would re-run on every render otherwise.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [topologies, topologyDefaults]);

  const chooseDemo = (name: string) => {
    const demo = topologies.find(row => row.topology === name)
      ?? (topologyDefaults?.topology === name ? topologyDefaults : null);
    if (demo) {
      applyDemo(demo);
    } else {
      setTopologyName(name);
    }
  };

  const currentDemo = topologies.find(demo => demo.topology === topologyName);

  const canGenerateTopology = Boolean(
    onGenerateTopology
    && topoSeedPassage.trim()
    && topoCanary.trim()
    && topoAgents >= 3
    && topoRounds >= 1
    && topoSendProb >= 0
    && topoSendProb <= 1
    && topoSpyDegree >= 1
    && !topoGenerating
    && !disabled
  );

  const generateTopology = async () => {
    if (!onGenerateTopology || !canGenerateTopology) return;
    setTopoGenerating(true);
    setTopoError(null);
    setTopoNotice(null);
    try {
      const request: CreateNetworkExperimentRequest = {
        topology: topologyName,
        num_agents: topoAgents,
        seed: topoSeed,
        rounds: topoRounds,
        send_prob: topoSendProb,
        spy_degree: topoSpyDegree,
        seed_passage: topoSeedPassage.trim(),
        canary_phrase: topoCanary.trim(),
        ...(topologyName === 'small_world'
          ? { k: topoK, rewire_prob: topoRewire }
          : {}),
        ...(topologyName === 'scale_free' ? { m_edges: topoM } : {}),
        ...(topologyName === 'modular'
          ? {
              num_clusters: topoClusters,
              intra_cluster_prob: topoIntra,
              inter_cluster_prob: topoInter,
            }
          : {}),
      };
      const result = await onGenerateTopology(request);
      if (!result.ok) {
        setTopoError(result.error ?? 'Could not create the topology run.');
        return;
      }
      setTopoNotice(
        `Run ${result.experiment_id ?? ''} created; opening its RDF topology.`
      );
    } catch (exc) {
      setTopoError(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setTopoGenerating(false);
    }
  };

  const chosenSchema = schemaPath || schemas[0]?.path || '';
  const canCreate =
    topic.trim().length > 0 &&
    cast.length >= 2 &&
    chosenSchema !== '' &&
    bindingIds.length === 0 &&
    !isLoadingSchema &&
    !creating &&
    !disabled;

  const toggleAgent = async (agent: ExperimentAgentSummary) => {
    if (cast.includes(agent.agent_id)) {
      setCast(previous => previous.filter(id => id !== agent.agent_id));
      return;
    }
    setCast(previous =>
      previous.includes(agent.agent_id)
        ? previous
        : [...previous, agent.agent_id]
    );
    if (agent.in_vault || bindingIds.includes(agent.agent_id) || !chosenSchema)
      return;
    setBindingIds(previous => [...previous, agent.agent_id]);
    setBindError(null);
    const result = await onBindAgent(agent.agent_id, chosenSchema);
    setBindingIds(previous => previous.filter(id => id !== agent.agent_id));
    if (!result.ok) {
      setBindError(
        `${agent.label}: ${result.error ?? 'could not write the binding note.'}`
      );
    }
  };

  const create = async () => {
    if (!canCreate) return;
    setCreating(true);
    setCreateError(null);
    try {
      const result = await onCreateScenario({
        topic: topic.trim(),
        schema: chosenSchema,
        cast,
        max_chars: maxChars,
      });
      if (!result.ok || !result.path) {
        setCreateError(result.error ?? 'Could not create the scenario note.');
        return;
      }
      setMode('existing');
    } catch (exc) {
      setCreateError(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setCreating(false);
    }
  };

  return (
    <div className="flex flex-col gap-4" style={{ width: '100%' }}>
      <div className="flex flex-wrap items-center gap-2">
        <div className="flex items-center gap-1" role="group" aria-label="Experiment source">
          {(['existing', 'new', 'network'] as const).map(option => (
            <button
              key={option}
              type="button"
              id={`experiment-mode-${option}`}
              aria-pressed={mode === option}
              onClick={() => {
                setMode(option);
                // The platform agent may have written a scenario note while
                // the console stayed open; make Existing see it immediately.
                if (option === 'existing') onRefreshOptions?.();
              }}
              disabled={disabled}
              className={`rounded-md px-2.5 py-1.5 text-[11px] font-semibold transition-colors cursor-pointer disabled:cursor-not-allowed disabled:opacity-50 ${
                mode === option
                  ? 'bg-slate-800 text-slate-100'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {option === 'existing'
                ? 'Existing scenario'
                : option === 'new'
                  ? 'New experiment'
                  : 'Topologies'}
            </button>
          ))}
        </div>
        {onRefreshOptions && (
          <button
            type="button"
            id="experiment-refresh-options"
            onClick={onRefreshOptions}
            disabled={disabled || isRefreshingOptions}
            title="Re-read scenarios and schema canvases from the vault"
            className="ml-auto flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-1.5 text-[10px] font-semibold text-slate-300 transition-colors hover:bg-slate-800 hover:text-white disabled:cursor-wait disabled:opacity-50"
          >
            <RefreshCw
              className={`h-3 w-3 ${isRefreshingOptions ? 'animate-spin' : ''}`}
            />
            <span>{isRefreshingOptions ? 'Refreshing…' : 'Refresh lists'}</span>
          </button>
        )}
      </div>
      {onRefreshOptions && (
        <p className="text-[10px] text-slate-500">
          Authored a scenario with the platform agent? Refresh the lists,
          then choose the new note under “Existing scenario”.
        </p>
      )}

      {mode === 'existing' ? (
        <>
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
              Scenario (topic)
              <div className="flex items-center gap-1.5">
                <select
                  id="experiment-scenario-select"
                  value={scenarioPath}
                  onChange={event => onChange({ scenarioPath: event.target.value })}
                  disabled={disabled}
                  className={`${selectClass} min-w-0 flex-1`}
                >
                  {scenarios.map(scenario => (
                    <option key={scenario.path} value={scenario.path}>
                      {scenario.title}
                      {scenario.error ? ' (invalid)' : ''}
                    </option>
                  ))}
                </select>
                {onRevealScenarios && (
                  <button
                    id="experiment-open-scenarios"
                    type="button"
                    onClick={onRevealScenarios}
                    title="Open the Senarios folder in the system explorer"
                    aria-label="Open the scenarios folder in the system explorer"
                    className="flex h-[30px] w-[30px] shrink-0 items-center justify-center rounded-md border border-slate-700 bg-slate-900 text-slate-300 transition-colors hover:bg-slate-800 hover:text-white cursor-pointer"
                  >
                    <FolderOpen className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            </label>
            <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
              Schema canvas (cast and turn order)
              <div className="flex items-center gap-1.5">
                <select
                  id="experiment-schema-select"
                  value={schemaPath}
                  onChange={event => onChange({ schemaPath: event.target.value })}
                  disabled={disabled}
                  className={`${selectClass} min-w-0 flex-1`}
                >
                  {schemas.map(schema => (
                    <option key={schema.path} value={schema.path}>
                      {schema.name}
                    </option>
                  ))}
                </select>
                {onRevealSchemas && (
                  <button
                    id="experiment-open-schemas"
                    type="button"
                    onClick={onRevealSchemas}
                    title="Open the Schemas folder in the system explorer"
                    aria-label="Open the schemas folder in the system explorer"
                    className="flex h-[30px] w-[30px] shrink-0 items-center justify-center rounded-md border border-slate-700 bg-slate-900 text-slate-300 transition-colors hover:bg-slate-800 hover:text-white cursor-pointer"
                  >
                    <FolderOpen className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
              {isLoadingSchema ? (
                <span className="text-[9px] font-normal normal-case tracking-normal text-slate-500">
                  Reading the schema cast…
                </span>
              ) : schemaCastError ? (
                <span
                  id="experiment-schema-cast-error"
                  className="text-[9px] font-normal normal-case tracking-normal text-red-300"
                >
                  {schemaCastError}
                </span>
              ) : schemaCast.length > 0 ? (
                <span
                  id="experiment-schema-cast-summary"
                  title={schemaCast.map(agent => agent.label).join(' → ')}
                  className="truncate text-[9px] font-normal normal-case tracking-normal text-slate-500"
                >
                  {schemaCast.length} agents ·{' '}
                  {schemaCast.map(agent => agent.label).join(' → ')}
                  {schemaClosedLoop ? ' ↺' : ''}
                </span>
              ) : null}
            </label>
          </div>

          <label className="flex max-w-[220px] flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
            Max statement characters
            <input
              id="experiment-max-chars"
              type="number"
              min={100}
              max={4000}
              value={maxChars}
              onChange={event => {
                const next = Number.parseInt(event.target.value, 10);
                onChange({ maxChars: Number.isFinite(next) ? next : 100 });
              }}
              disabled={disabled}
              className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1.5 text-xs font-normal text-slate-100"
            />
          </label>
        </>
      ) : mode === 'new' ? (
        <div className="flex flex-col gap-3">
          <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
            Topic
            <textarea
              id="experiment-new-topic"
              value={topic}
              onChange={event => setTopic(event.target.value)}
              rows={3}
              placeholder="What should the deliberators deliberate?"
              disabled={disabled}
              className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1.5 text-xs font-normal normal-case tracking-normal text-slate-100"
            />
          </label>

          <fieldset className="flex flex-col gap-1">
            <legend className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
              Deliberators
              {schemaCast.length > 0 ? ' · fixed by the schema' : ''}
            </legend>
            {isLoadingSchema ? (
              <p className="rounded-md border border-slate-800 bg-slate-900/50 px-2 py-2 text-xs text-slate-400">
                Reading the schema cast…
              </p>
            ) : schemaCastError ? (
              <p
                id="experiment-schema-cast-error"
                className="rounded-md border border-red-500/40 bg-red-500/10 px-2 py-1.5 text-xs text-red-200"
              >
                {schemaCastError}
              </p>
            ) : schemaCast.length > 0 ? (
              <div
                id="experiment-schema-cast"
                className="rounded-md border border-slate-800 bg-slate-900/50 p-1.5"
              >
                {schemaCast.map((agent, index) => (
                  <div
                    key={agent.agent_id}
                    data-schema-agent={agent.agent_id}
                    className="flex items-center gap-2 rounded px-2 py-1 text-xs text-slate-200"
                  >
                    <span className="w-4 shrink-0 text-right text-[9px] font-mono text-slate-500">
                      {index + 1}
                    </span>
                    <span className="min-w-0 truncate">{agent.label}</span>
                    <code className="min-w-0 truncate text-[9px] text-slate-500">
                      {agent.agent_id}
                    </code>
                    <span className="ml-auto shrink-0 rounded-full border border-sky-500/25 bg-sky-500/10 px-1.5 py-0.5 text-[8px] font-mono text-sky-300">
                      {agent.model || 'default'}
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <div
                id="experiment-new-cast"
                className="max-h-48 overflow-auto rounded-md border border-slate-800 bg-slate-900/50 p-1.5"
              >
                {agents.length === 0 && (
                  <p className="px-2 py-1.5 text-xs text-slate-500">
                    No castable agents in this library.
                  </p>
                )}
                {agents.map(agent => (
                  <label
                    key={agent.agent_id}
                    data-agent-row={agent.agent_id}
                    title={`${agent.label} — ${agent.agent_id}`}
                    className="flex cursor-pointer items-center gap-2 rounded px-2 py-1 text-xs text-slate-200 hover:bg-slate-800/70"
                  >
                    <input
                      type="checkbox"
                      checked={cast.includes(agent.agent_id)}
                      onChange={() => void toggleAgent(agent)}
                      disabled={disabled}
                      className="h-3.5 w-3.5 accent-amber-400"
                    />
                    <span className="min-w-0 flex-1">
                      <span className="block truncate">{agent.label}</span>
                      <code
                        title="Agent id — paste into Screen 2 → Agent ids to search this politician"
                        className="block truncate font-mono text-[8px] text-slate-500"
                      >
                        {agent.agent_id}
                      </code>
                    </span>
                    <span className="text-slate-500">· {agent.model}</span>
                    <span className="text-slate-500">
                      ·{' '}
                      {agent.memory_count === null
                        ? 'records unknown'
                        : `${agent.memory_count} record${
                            agent.memory_count === 1 ? '' : 's'
                          }`}
                    </span>
                    {bindingIds.includes(agent.agent_id) && (
                      <span className="ml-auto text-[9px] text-amber-300">
                        binding…
                      </span>
                    )}
                  </label>
                ))}
              </div>
            )}
            <p className="text-[10px] text-slate-500">
              {schemaCast.length > 0
                ? 'The schema canvas fixes the cast and the speaking order. '
                  + 'Edit and save the canvas to change them.'
                : 'Selecting an agent that lives only in the library writes '
                  + 'its binding note into the vault once; the schema needs '
                  + 'that note to cast it.'}
            </p>
          </fieldset>

          <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
            Schema canvas (cast and turn order)
            <select
              id="experiment-new-schema"
              value={chosenSchema}
              onChange={event => onChange({ schemaPath: event.target.value })}
              disabled={disabled || isLoadingSchema}
              className={selectClass}
            >
              {schemas.map(schema => (
                <option key={schema.path} value={schema.path}>
                  {schema.name}
                </option>
              ))}
            </select>
          </label>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              id="experiment-new-create"
              onClick={() => void create()}
              disabled={!canCreate}
              className="flex items-center gap-1.5 rounded-md border border-amber-500/50 bg-amber-500/15 px-3 py-1.5 text-[11px] font-bold text-amber-100 transition-colors hover:bg-amber-500/25 disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer"
            >
              <Sparkles className="h-3.5 w-3.5" />
              Create &amp; preview
            </button>
            <span className="text-[10px] text-slate-500">
              {cast.length} selected · the cast must match the schema exactly.
              Creating the note returns here for review and run.
            </span>
          </div>

          {createError && (
            <p
              id="experiment-new-error"
              className="rounded-md border border-red-500/40 bg-red-500/10 px-2 py-1.5 text-xs text-red-200"
            >
              {createError}
            </p>
          )}
          {bindError && (
            <p
              id="experiment-new-bind-error"
              className="rounded-md border border-amber-500/40 bg-amber-500/10 px-2 py-1.5 text-xs text-amber-200"
            >
              {bindError}
            </p>
          )}
        </div>
      ) : (
        <p className="text-[11px] text-slate-400">
          Pick a topology demo or a saved run. The form is prefilled with the
          demo&apos;s scenario, seed passage and parameters; generating a run
          writes it into the vault and opens it in the RDF Topology view.
        </p>
      )}

      {mode === 'existing' && (
      <>
      <section
        id="experiment-preview"
        className="rounded-lg border border-slate-800 bg-slate-900/60 p-3"
      >
        {error ? (
          <p
            id="experiment-preview-error"
            className="rounded-md border border-red-500/40 bg-red-500/10 px-2 py-1.5 text-xs text-red-200"
          >
            {error}
          </p>
        ) : isPreviewing ? (
          <p className="text-xs text-slate-400">Validating the chain…</p>
        ) : null}

        {turns.length > 0 && (
          <>
            <div
              id="experiment-preview-chain"
              className="flex flex-wrap items-center gap-1.5"
            >
              {turns.map((turn, index) => (
                <Fragment key={turn.index}>
                  {index > 0 && (
                    <span className="text-xs text-slate-500">→</span>
                  )}
                  <span className={chip}>
                    ({turn.index}) {turn.label}
                  </span>
                </Fragment>
              ))}
              {preview?.closed_loop && (
                <span className={chip} title="The last statement closes the loop">
                  ↺
                </span>
              )}
            </div>
            <p className="mt-2 text-[11px] text-slate-400">
              {turns.length} turns · {preview?.provider_calls ?? 0} base calls ·
              one lap
            </p>
          </>
        )}

        {preview?.warnings && preview.warnings.length > 0 && (
          <ul className="mt-2 list-disc pl-4 text-[11px] text-amber-200">
            {preview.warnings.map(warning => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        )}
      </section>

      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          id="experiment-overview"
          onClick={onCreateOverview}
          disabled={disabled || isCreatingOverview || !preview?.ok}
          className="flex items-center gap-1.5 rounded-md border border-sky-500/40 bg-sky-500/10 px-2.5 py-1.5 text-[11px] font-semibold text-sky-200 transition-colors hover:bg-sky-500/20 disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer"
        >
          <Eye className="h-3.5 w-3.5" />
          Create overview canvas
        </button>
        {overviewPath && (
          <code
            id="experiment-overview-path"
            className="rounded bg-slate-900 px-2 py-1 font-mono text-[10px] text-emerald-300"
          >
            {overviewPath}
          </code>
        )}
        {overviewError && (
          <span
            id="experiment-overview-error"
            className="text-[11px] text-red-300"
          >
            {overviewError}
          </span>
        )}
      </div>
      <p className="text-[10px] text-slate-500">
        A read-only canvas of this cast on the schema layout — open it in
        Obsidian beside the schema.
      </p>

      <div
        id="experiment-cognitive-policy"
        className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-md border border-violet-900/50 bg-violet-950/20 px-3 py-2"
      >
        <label className="flex cursor-pointer items-center gap-1.5 text-[11px] text-violet-100">
          <input
            type="checkbox"
            checked={deepThought}
            onChange={event => onChange({ deepThought: event.target.checked })}
            disabled={disabled}
            className="h-3 w-3 accent-violet-500"
          />
          DeepThought (Slow System 2)
        </label>
        <label className="flex items-center gap-1.5 text-[10px] text-slate-400">
          Reasoning budget
          <select
            value={thinkingTier}
            onChange={event => onChange({
              thinkingTier: event.target.value as
                'auto' | 'standard' | 'deliberative',
            })}
            disabled={disabled || !deepThought}
            className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-[10px] text-slate-200 disabled:opacity-50"
          >
            <option value="auto">Auto · adaptive</option>
            <option value="standard">Standard · 1024 ceiling</option>
            <option value="deliberative">Deliberative · 4000 ceiling</option>
          </select>
        </label>
        <label
          className="flex cursor-pointer items-center gap-1.5 text-[10px] text-amber-200/80"
          title="Controlled ablation: let token pressure drop turns into System-1 heuristics."
        >
          <input
            type="checkbox"
            checked={allowSystem1Fatigue}
            onChange={event => onChange({
              allowSystem1Fatigue: event.target.checked,
            })}
            disabled={disabled}
            className="h-3 w-3 accent-amber-500"
          />
          Allow System-1 fatigue (ablation)
        </label>
        <label
          className="flex cursor-pointer items-center gap-1.5 text-[10px] text-cyan-200/80"
          title="Administer the same 5-axis Likert instrument before and after deliberation."
        >
          <input
            type="checkbox"
            checked={measureAttitudes}
            onChange={event => onChange({
              measureAttitudes: event.target.checked,
            })}
            disabled={disabled}
            className="h-3 w-3 accent-cyan-500"
          />
          Measure attitudes (pre/post survey)
        </label>
      </div>

      <div>
        <button
          type="button"
          id="experiment-initiate"
          onClick={onInitiate}
          disabled={disabled || isPreviewing || !preview?.ok}
          className="flex items-center gap-2 rounded-md border border-amber-500/50 bg-amber-500/15 px-4 py-2 text-xs font-bold text-amber-100 transition-colors hover:bg-amber-500/25 disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer"
        >
          <FlaskConical className="h-4 w-4" />
          Initiate deliberation experiment
        </button>
      </div>

      <p className="text-[10px] text-slate-500">
        The scenario and schema are independent vault files: any scenario can
        run with any schema. Edit them in Obsidian; this console only launches
        and records.
      </p>
      </>
      )}

      {mode === 'network' && (
      <>
      <section
        id="experiment-topology-form"
        className="rounded-lg border border-slate-800 bg-slate-900/40 p-3"
      >
        <div className="mb-2">
          <h3 className="text-[11px] font-bold uppercase tracking-wide text-slate-300">
            Topology experiment
          </h3>
          <p className="mt-0.5 text-[10px] text-slate-500">
            {currentDemo ? (
              <>
                <span className="text-slate-300">{currentDemo.title}</span>
                {' — '}
                {currentDemo.analog}. {currentDemo.description}
              </>
            ) : (
              'Configure the selected graph and generate a run.'
            )}
          </p>
        </div>

        <div className="grid gap-2 sm:grid-cols-2">
          <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
            Graph
            <select
              id="experiment-topology-select"
              value={topologyName}
              onChange={event => chooseDemo(event.target.value)}
              disabled={disabled || topoGenerating}
              className={selectClass}
            >
              {topologies.map(demo => (
                <option key={demo.topology} value={demo.topology}>
                  {demo.label}
                </option>
              ))}
              {!topologies.some(demo => demo.topology === topologyName) && (
                <option value={topologyName}>{topologyName}</option>
              )}
            </select>
          </label>
          <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
            Default scenario
            <select
              id="experiment-topology-scenario"
              value={topoScenario}
              onChange={event => {
                setTopoScenario(event.target.value);
                onScenarioChange?.(event.target.value);
              }}
              disabled={disabled || topoGenerating}
              className={selectClass}
            >
              {scenarios.map(scenario => (
                <option key={scenario.path} value={scenario.path}>
                  {scenario.title}
                </option>
              ))}
              {topoScenario
                && !scenarios.some(scenario => scenario.path === topoScenario)
                && (
                  <option value={topoScenario}>{topoScenario}</option>
                )}
            </select>
          </label>
        </div>

        <div className="mt-2 grid gap-2 sm:grid-cols-3">
          <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
            Agents
            <input
              id="experiment-topology-agents"
              type="number"
              min={3}
              value={topoAgents}
              onChange={event => setTopoAgents(
                Number.parseInt(event.target.value, 10) || 3)}
              disabled={disabled || topoGenerating}
              className={inputClass}
            />
          </label>
          <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
            Seed
            <input
              id="experiment-topology-seed"
              type="number"
              value={topoSeed}
              onChange={event => setTopoSeed(
                Number.parseInt(event.target.value, 10) || 0)}
              disabled={disabled || topoGenerating}
              className={inputClass}
            />
          </label>
          <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
            Rounds
            <input
              id="experiment-topology-rounds"
              type="number"
              min={1}
              value={topoRounds}
              onChange={event => setTopoRounds(
                Number.parseInt(event.target.value, 10) || 1)}
              disabled={disabled || topoGenerating}
              className={inputClass}
            />
          </label>
          <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
            Send probability
            <input
              id="experiment-topology-send-prob"
              type="number"
              min={0}
              max={1}
              step={0.05}
              value={topoSendProb}
              onChange={event => setTopoSendProb(
                Number(event.target.value) || 0)}
              disabled={disabled || topoGenerating}
              className={inputClass}
            />
          </label>
          <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
            Spy degree
            <input
              id="experiment-topology-spy-degree"
              type="number"
              min={1}
              value={topoSpyDegree}
              onChange={event => setTopoSpyDegree(
                Number.parseInt(event.target.value, 10) || 1)}
              disabled={disabled || topoGenerating}
              className={inputClass}
            />
          </label>
          {topologyName === 'small_world' && (
            <>
              <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                Ring k
                <input
                  id="experiment-topology-k"
                  type="number"
                  min={2}
                  step={2}
                  value={topoK}
                  onChange={event => setTopoK(
                    Number.parseInt(event.target.value, 10) || 20)}
                  disabled={disabled || topoGenerating}
                  className={inputClass}
                />
              </label>
              <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                Rewire p
                <input
                  id="experiment-topology-rewire"
                  type="number"
                  min={0}
                  max={1}
                  step={0.05}
                  value={topoRewire}
                  onChange={event => setTopoRewire(
                    Number(event.target.value) || 0)}
                  disabled={disabled || topoGenerating}
                  className={inputClass}
                />
              </label>
            </>
          )}
          {topologyName === 'scale_free' && (
            <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
              Edges per new node (m)
              <input
                id="experiment-topology-m"
                type="number"
                min={1}
                value={topoM}
                onChange={event => setTopoM(
                  Number.parseInt(event.target.value, 10) || 1)}
                disabled={disabled || topoGenerating}
                className={inputClass}
              />
            </label>
          )}
          {topologyName === 'modular' && (
            <>
              <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                Clusters
                <input
                  id="experiment-topology-clusters"
                  type="number"
                  min={2}
                  value={topoClusters}
                  onChange={event => setTopoClusters(
                    Number.parseInt(event.target.value, 10) || 2)}
                  disabled={disabled || topoGenerating}
                  className={inputClass}
                />
              </label>
              <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                Intra probability
                <input
                  id="experiment-topology-intra"
                  type="number"
                  min={0}
                  max={1}
                  step={0.05}
                  value={topoIntra}
                  onChange={event => setTopoIntra(
                    Number(event.target.value) || 0)}
                  disabled={disabled || topoGenerating}
                  className={inputClass}
                />
              </label>
              <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                Inter probability
                <input
                  id="experiment-topology-inter"
                  type="number"
                  min={0}
                  max={1}
                  step={0.05}
                  value={topoInter}
                  onChange={event => setTopoInter(
                    Number(event.target.value) || 0)}
                  disabled={disabled || topoGenerating}
                  className={inputClass}
                />
              </label>
            </>
          )}
        </div>

        <label className="mt-2 flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
          Seed passage
          <textarea
            id="experiment-topology-seed-passage"
            rows={3}
            value={topoSeedPassage}
            onChange={event => setTopoSeedPassage(event.target.value)}
            disabled={disabled || topoGenerating}
            className={inputClass}
          />
        </label>
        <label className="mt-2 flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
          Canary phrase
          <input
            id="experiment-topology-canary"
            type="text"
            value={topoCanary}
            onChange={event => setTopoCanary(event.target.value)}
            disabled={disabled || topoGenerating}
            className={inputClass}
          />
        </label>

        <div className="mt-2 flex flex-wrap items-center gap-3">
          <button
            type="button"
            id="experiment-topology-generate"
            onClick={() => void generateTopology()}
            disabled={!canGenerateTopology}
            className="flex items-center gap-1.5 rounded-md border border-amber-500/50 bg-amber-500/15 px-3 py-1.5 text-[11px] font-bold text-amber-100 transition-colors hover:bg-amber-500/25 disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer"
          >
            <Play className="h-3.5 w-3.5" />
            {topoGenerating ? 'Generating…' : 'Generate graph & open RDF'}
          </button>
          <span className="text-[10px] text-slate-500">
            Writes the graph under EXPERIMENTS/Networks. No model call;
            use Start diffusion to run the live passages.
          </span>
        </div>
        {topoError && (
          <p
            id="experiment-topology-error"
            className="mt-2 rounded-md border border-red-500/40 bg-red-500/10 px-2 py-1.5 text-xs text-red-200"
          >
            {topoError}
          </p>
        )}
        {topoNotice && (
          <p
            id="experiment-topology-notice"
            className="mt-2 rounded-md border border-emerald-500/40 bg-emerald-500/10 px-2 py-1.5 text-xs text-emerald-200"
          >
            {topoNotice}
          </p>
        )}
      </section>

      <section
        id="experiment-networks"
        className="rounded-lg border border-slate-800 bg-slate-900/40 p-3"
      >
        <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h3 className="text-[11px] font-bold uppercase tracking-wide text-slate-300">
              Saved topology runs
            </h3>
            <p className="mt-0.5 text-[10px] text-slate-500">
              Generated runs under{' '}
              <code className="text-slate-400">EXPERIMENTS/Networks</code>.
              Open a run&apos;s RDF topology or its authored Obsidian canvas.
            </p>
          </div>
          <span className="text-[10px] font-mono text-slate-500">
            {networks.length} {networks.length === 1 ? 'run' : 'runs'}
          </span>
        </div>

        {networks.length === 0 ? (
          <p className="rounded-md border border-dashed border-slate-800 px-2 py-2 text-[11px] text-slate-500">
            No topology runs yet. Generate one above with{' '}
            <code className="text-slate-400">
              venv/bin/python scripts/small_world_experiment.py
            </code>
            .
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[780px] text-left text-[11px]">
              <thead className="text-[9px] uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="py-1 pr-2 font-semibold">Experiment</th>
                  <th className="py-1 pr-2 font-semibold">Topology</th>
                  <th className="py-1 pr-2 font-semibold">Agents</th>
                  <th className="py-1 pr-2 font-semibold">Edges</th>
                  <th className="py-1 pr-2 font-semibold">Clustering</th>
                  <th className="py-1 pr-2 font-semibold">Bridges</th>
                  <th className="py-1 pr-2 font-semibold">Final coverage</th>
                  <th className="py-1 font-semibold">Schematic</th>
                </tr>
              </thead>
              <tbody>
                {networks.map(network => (
                  <tr
                    key={network.experiment_id}
                    id={`experiment-network-row-${network.experiment_id}`}
                    className="border-t border-slate-800/70"
                  >
                    <td className="py-1.5 pr-2 font-mono text-slate-200">
                      {network.experiment_id}
                      {network.error && (
                        <span className="ml-1 text-red-300">(invalid)</span>
                      )}
                    </td>
                    <td className="py-1.5 pr-2 text-slate-300">
                      {network.topology_label || network.topology}
                    </td>
                    <td className="py-1.5 pr-2 font-mono text-slate-300">
                      {network.nodes}
                    </td>
                    <td className="py-1.5 pr-2 font-mono text-slate-300">
                      {network.edges}
                    </td>
                    <td className="py-1.5 pr-2 font-mono text-slate-300">
                      {network.clustering == null
                        ? '—'
                        : network.clustering.toFixed(3)}
                    </td>
                    <td className="py-1.5 pr-2 font-mono text-slate-300">
                      {network.shortcuts}
                    </td>
                    <td className="py-1.5 pr-2 font-mono text-slate-300">
                      {network.final_coverage == null
                        ? '—'
                        : `${(network.final_coverage * 100).toFixed(1)}%`}
                    </td>
                    <td className="py-1.5">
                      <div className="flex flex-wrap gap-1">
                        <button
                          type="button"
                          id={`experiment-network-rdf-${network.experiment_id}`}
                          onClick={() =>
                            onOpenNetworkRdf?.(network.experiment_id)
                          }
                          disabled={
                            disabled || !onOpenNetworkRdf || !!network.error
                          }
                          title="Load this run's neighbour graph in the RDF Topology view"
                          className="flex items-center gap-1 rounded border border-fuchsia-500/40 bg-fuchsia-500/10 px-2 py-0.5 text-[10px] font-semibold text-fuchsia-200 transition-colors hover:bg-fuchsia-500/20 disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer"
                        >
                          <Network className="h-3 w-3" />
                          RDF
                        </button>
                        <button
                          type="button"
                          id={`experiment-network-canvas-${network.experiment_id}`}
                          onClick={() =>
                            onOpenNetworkCanvas?.(network.canvas_path)
                          }
                          disabled={
                            disabled ||
                            !onOpenNetworkCanvas ||
                            !!network.error
                          }
                          title="Open this run's Network.canvas in the Obsidian Canvas view"
                          className="flex items-center gap-1 rounded border border-sky-500/40 bg-sky-500/10 px-2 py-0.5 text-[10px] font-semibold text-sky-200 transition-colors hover:bg-sky-500/20 disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer"
                        >
                          <LayoutGrid className="h-3 w-3" />
                          Canvas
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
      </>
      )}
    </div>
  );
}
