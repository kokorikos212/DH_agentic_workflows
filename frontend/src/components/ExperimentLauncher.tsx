import { Fragment } from 'react';
import { Eye, FlaskConical } from 'lucide-react';
import type {
  ExperimentPreview,
  ExperimentScenarioSummary,
  ExperimentSchemaSummary,
} from '../api';

interface Props {
  scenarios: ExperimentScenarioSummary[];
  schemas: ExperimentSchemaSummary[];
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
  disabled: boolean;
}

const chip =
  'inline-flex items-center rounded-full border border-slate-700 bg-slate-900 ' +
  'px-2 py-0.5 font-mono text-[10px] text-slate-300';

/** Pick the scenario and schema, show the pass chain, and launch one lap.
 *
 * The launcher owns no state: every choice is lifted to the console, so a
 * tab switch or a preview refresh never loses the selection. */
export default function ExperimentLauncher({
  scenarios,
  schemas,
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
  disabled,
}: Props) {
  const turns = preview?.turns ?? [];

  return (
    <div className="flex flex-col gap-4" style={{ width: '100%' }}>
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
          Scenario
          <select
            id="experiment-scenario-select"
            value={scenarioPath}
            onChange={event => onChange({ scenarioPath: event.target.value })}
            disabled={disabled}
            className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1.5 text-xs font-normal normal-case tracking-normal text-slate-100"
          >
            {scenarios.map(scenario => (
              <option key={scenario.path} value={scenario.path}>
                {scenario.title}
                {scenario.error ? ' (invalid)' : ''}
              </option>
            ))}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
          Schema canvas
          <select
            id="experiment-schema-select"
            value={schemaPath}
            onChange={event => onChange({ schemaPath: event.target.value })}
            disabled={disabled}
            className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1.5 text-xs font-normal normal-case tracking-normal text-slate-100"
          >
            {schemas.map(schema => (
              <option key={schema.path} value={schema.path}>
                {schema.name}
              </option>
            ))}
          </select>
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
        The scenario and schema are vault files. Edit them in Obsidian; this
        console only launches and records.
      </p>
    </div>
  );
}
