import { Fragment, useState } from 'react';
import { Eye, FlaskConical, FolderOpen, Sparkles } from 'lucide-react';
import type {
  ExperimentAgentSummary,
  ExperimentPreview,
  ExperimentScenarioSummary,
  ExperimentSchemaSummary,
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
  agents: ExperimentAgentSummary[];
  scenarioPath: string;
  schemaPath: string;
  maxChars: number;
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
  }) => void;
  onInitiate: () => void;
  onCreateOverview: () => void;
  onCreateScenario: (request: CreateScenarioRequest) => Promise<ScenarioResult>;
  onBindAgent: (agentId: string, schema: string) => Promise<ScenarioResult>;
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
  agents,
  scenarioPath,
  schemaPath,
  maxChars,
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
  onRevealScenarios,
  onRevealSchemas,
  disabled,
}: Props) {
  const turns = preview?.turns ?? [];
  const [mode, setMode] = useState<'existing' | 'new'>('existing');
  const [topic, setTopic] = useState('');
  const [cast, setCast] = useState<string[]>([]);
  const [newSchemaPath, setNewSchemaPath] = useState('');
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);
  const [bindingIds, setBindingIds] = useState<string[]>([]);
  const [bindError, setBindError] = useState<string | null>(null);

  const chosenSchema = newSchemaPath || schemaPath || schemas[0]?.path || '';
  const canCreate =
    topic.trim().length > 0 &&
    cast.length >= 2 &&
    chosenSchema !== '' &&
    bindingIds.length === 0 &&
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
      <div className="flex items-center gap-1" role="group" aria-label="Experiment source">
        {(['existing', 'new'] as const).map(option => (
          <button
            key={option}
            type="button"
            id={`experiment-mode-${option}`}
            aria-pressed={mode === option}
            onClick={() => setMode(option)}
            disabled={disabled}
            className={`rounded-md px-2.5 py-1.5 text-[11px] font-semibold transition-colors cursor-pointer disabled:cursor-not-allowed disabled:opacity-50 ${
              mode === option
                ? 'bg-slate-800 text-slate-100'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            {option === 'existing' ? 'Existing scenario' : 'New experiment'}
          </button>
        ))}
      </div>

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
      ) : (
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
            </legend>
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
                  className="flex cursor-pointer items-center gap-2 rounded px-2 py-1 text-xs text-slate-200 hover:bg-slate-800/70"
                >
                  <input
                    type="checkbox"
                    checked={cast.includes(agent.agent_id)}
                    onChange={() => void toggleAgent(agent)}
                    disabled={disabled}
                    className="h-3.5 w-3.5 accent-amber-400"
                  />
                  <span>{agent.label}</span>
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
            <p className="text-[10px] text-slate-500">
              Selecting an agent that lives only in the library writes its
              binding note into the vault once; the schema needs that note to
              cast it.
            </p>
          </fieldset>

          <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
            Schema canvas (cast and turn order)
            <select
              id="experiment-new-schema"
              value={chosenSchema}
              onChange={event => setNewSchemaPath(event.target.value)}
              disabled={disabled}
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
              {cast.length} selected · the cast must match the schema exactly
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
      )}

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
    </div>
  );
}
