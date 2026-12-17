import { useEffect, useRef, useState } from 'react';
import { FlaskConical, X } from 'lucide-react';
import { api } from '../api';
import { SESSION_ENDED_EVENT, hasActiveSession } from '../apiConfig';
import type {
  CreateNetworkExperimentRequest,
  ExperimentAgentSummary,
  ExperimentAttitudeAudit,
  ExperimentAttitudeEvent,
  ExperimentFinal,
  ExperimentNetworkSummary,
  ExperimentOptionsResponse,
  ExperimentPreview,
  ExperimentScenarioSummary,
  ExperimentSchemaAgent,
  ExperimentSchemaSummary,
  ExperimentTurnEvent,
  NetworkDiffusionFinal,
  StudioHandoff,
  TopologyDemoSummary,
  TopologyDefaults,
} from '../api';
import ExperimentLauncher from './ExperimentLauncher';
import type {
  CreateScenarioRequest,
  ScenarioResult,
} from './ExperimentLauncher';
import AttitudeAuditPanel from './AttitudeAuditPanel';
import DeliberationMonitor, {
  type DiffusionLaunch,
} from './DeliberationMonitor';
import ExperimentLogBrowser from './ExperimentLogBrowser';
import ExperimentReports from './ExperimentReports';
import ExperimentTelemetryTerminal from './ExperimentTelemetryTerminal';
import ExperimentTurnCard from './ExperimentTurnCard';

interface Props {
  open: boolean;
  user: string;
  project: string;
  personaFolder?: string;
  onClose: () => void;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
  /** Load one small-world run into the parent's RDF Topology view. */
  onOpenNetworkRdf?: (experimentId: string) => void;
  /** Open one small-world run's Network.canvas in the parent's spatial view. */
  onOpenNetworkCanvas?: (canvasPath: string) => void;
  /** Prefill the topology form with the demo selected in the RDF view. */
  topologyDefaults?: TopologyDefaults | null;
  /** A tab the parent asks the console to show when it opens. */
  requestedTab?: ConsoleTab;
  /** Bumps on every request so the same tab can be re-applied. */
  requestedTabSeq?: number;
  /** The schema canvas the user launched from (a saved experiment schema).
   *  It is selected on open and its cast prefills the new-scenario form. */
  initialSchemaPath?: string;
  /** Speech/agent selection handed over from the retrieval workbench. */
  studioHandoff?: StudioHandoff | null;
  /** A diffusion launch from the Studio's Start diffusion button. */
  diffusion?: DiffusionLaunch | null;
  /** The terminal diffusion envelope, for the Studio's notices. */
  onDiffusionFinal?: (final: NetworkDiffusionFinal) => void;
}

export type ConsoleTab =
  | 'setup' | 'deliberation' | 'telemetry' | 'turns' | 'logs' | 'reports';

type Phase = 'idle' | 'running' | 'complete' | 'cancelled' | 'failed';
type Tab = ConsoleTab;

function pickFirstValid(
  response: ExperimentOptionsResponse
): ExperimentScenarioSummary | null {
  return (response.scenarios ?? []).find(row => !row.error) ?? null;
}

/** A schema row for a canvas the options endpoint just has not listed yet. */
function schemaSummaryFor(path: string): ExperimentSchemaSummary {
  const file = path.split('/').pop() || path;
  return {
    name: file.replace(/\.canvas$/i, ''),
    path,
    node_count: 0,
    edge_count: 0,
  };
}

/** The experiment console: setup, telemetry terminal and past logs.
 *
 * Every choice is held here; the child components are presentational. The
 * run's `append` events are concatenated in arrival order, so the terminal
 * shows exactly the Markdown the log file receives. */
export default function ExperimentConsole({
  open,
  user,
  project,
  personaFolder,
  onClose,
  onLog,
  onOpenNetworkRdf,
  onOpenNetworkCanvas,
  topologyDefaults,
  requestedTab,
  requestedTabSeq,
  initialSchemaPath = '',
  studioHandoff = null,
  diffusion = null,
  onDiffusionFinal,
}: Props) {
  const [tab, setTab] = useState<Tab>('setup');
  const [setupMode, setSetupMode] = useState<'schema' | 'deliberation'>(
    'schema');
  const [scenarios, setScenarios] = useState<ExperimentScenarioSummary[]>([]);
  const [schemas, setSchemas] = useState<ExperimentSchemaSummary[]>([]);
  const [networks, setNetworks] = useState<ExperimentNetworkSummary[]>([]);
  const [topologies, setTopologies] = useState<TopologyDemoSummary[]>([]);
  const [agents, setAgents] = useState<ExperimentAgentSummary[]>([]);
  const [optionsError, setOptionsError] = useState<string | null>(null);
  const [isRefreshingOptions, setIsRefreshingOptions] = useState(false);
  const [scenarioPath, setScenarioPath] = useState('');
  const [schemaPath, setSchemaPath] = useState('');
  const [schemaCast, setSchemaCast] = useState<ExperimentSchemaAgent[]>([]);
  const [schemaCastError, setSchemaCastError] = useState<string | null>(null);
  const [schemaClosedLoop, setSchemaClosedLoop] = useState(false);
  const [isLoadingSchema, setIsLoadingSchema] = useState(false);
  const [maxChars, setMaxChars] = useState(600);
  const [deepThought, setDeepThought] = useState(true);
  const [thinkingTier, setThinkingTier] =
    useState<'auto' | 'standard' | 'deliberative'>('auto');
  const [allowSystem1Fatigue, setAllowSystem1Fatigue] = useState(false);
  const [measureAttitudes, setMeasureAttitudes] = useState(false);
  const [attitudeAudit, setAttitudeAudit] =
    useState<ExperimentAttitudeAudit | null>(null);
  const [attitudeEvents, setAttitudeEvents] =
    useState<ExperimentAttitudeEvent[]>([]);
  const [preview, setPreview] = useState<ExperimentPreview | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [isPreviewing, setIsPreviewing] = useState(false);
  const [phase, setPhase] = useState<Phase>('idle');
  const [terminalText, setTerminalText] = useState('');
  const [turns, setTurns] = useState<ExperimentTurnEvent[]>([]);
  const [progress, setProgress] = useState('');
  const [logPath, setLogPath] = useState('');
  const [final, setFinal] = useState<ExperimentFinal | null>(null);
  const [overviewPath, setOverviewPath] = useState<string | null>(null);
  const [isCreatingOverview, setIsCreatingOverview] = useState(false);
  const [overviewError, setOverviewError] = useState<string | null>(null);
  const [logsRefreshSeq, setLogsRefreshSeq] = useState(0);

  const abortRef = useRef<AbortController | null>(null);
  const runIdRef = useRef<string | null>(null);
  const previewSeqRef = useRef(0);

  useEffect(() => {
    if (!open || !requestedTab) return;
    if (requestedTab === 'deliberation') {
      setTab('setup');
      setSetupMode('deliberation');
      return;
    }
    if (requestedTab === 'setup') {
      setTab('setup');
      setSetupMode('schema');
      return;
    }
    setTab(requestedTab);
  }, [open, requestedTab, requestedTabSeq]);

  // A live diffusion launch always belongs to the multi-agent mode; the
  // monitor reads the launch token itself and starts once.
  useEffect(() => {
    if (diffusion) setSetupMode('deliberation');
  }, [diffusion]);

  /** Apply one options response. ``preserve`` keeps the current pair when
   *  it still exists (a manual refresh), instead of resetting to defaults. */
  const applyOptions = (
    response: ExperimentOptionsResponse,
    preserve: boolean,
  ) => {
    const nextScenarios = response.scenarios ?? [];
    let nextSchemas = response.schemas ?? [];
    // The canvas the user launched from may not have reached the options
    // response yet (or may be missing for a moment); keep it selectable.
    if (initialSchemaPath
        && !nextSchemas.some(row => row.path === initialSchemaPath)) {
      nextSchemas = [schemaSummaryFor(initialSchemaPath), ...nextSchemas];
    }
    setScenarios(nextScenarios);
    setSchemas(nextSchemas);
    setNetworks(response.networks ?? []);
    setTopologies(response.topologies ?? []);
    setAgents(response.agents ?? []);

    const fallback = pickFirstValid(response);
    const keptScenario = preserve
      ? nextScenarios.find(row => row.path === scenarioPath)
      : null;
    const scenario = keptScenario ?? fallback;
    const preferredSchema = initialSchemaPath
      ? nextSchemas.find(row => row.path === initialSchemaPath)
      : undefined;
    const schema = (preserve
      ? nextSchemas.find(row => row.path === schemaPath)
      : null) ?? preferredSchema ?? nextSchemas[0];
    setScenarioPath(scenario?.path ?? '');
    setSchemaPath(schema?.path ?? '');
    // A refresh keeps an explicit statement-cap override for the scenario
    // already selected; switching scenarios resets it from the note.
    setMaxChars(keptScenario ? maxChars : scenario?.max_chars ?? 600);
  };

  // Load the pickers whenever the console opens for a project.
  useEffect(() => {
    if (!open || !hasActiveSession()) return;
    let cancelled = false;
    setOptionsError(null);
    const controller = new AbortController();
    const stop = () => controller.abort();
    window.addEventListener(SESSION_ENDED_EVENT, stop);
    api
      .getExperimentOptions(user, project, controller.signal, personaFolder)
      .then(response => {
        if (cancelled || controller.signal.aborted) return;
        if (!response.ok) {
          setOptionsError(
            response.error ?? 'Could not read the experiment options.'
          );
          return;
        }
        applyOptions(response, false);
      })
      .catch((exc: unknown) => {
        if (!cancelled && !controller.signal.aborted) {
          setOptionsError(exc instanceof Error ? exc.message : String(exc));
        }
      });
    return () => {
      cancelled = true;
      window.removeEventListener(SESSION_ENDED_EVENT, stop);
      controller.abort();
    };
    // The selection setters are intentionally not dependencies; only a new
    // open or a new launch schema should reset the pickers.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, user, project, personaFolder, initialSchemaPath]);

  /** Re-read scenarios/schemas, e.g. after the platform agent wrote a
   *  scenario note while this console was open. */
  const refreshOptions = async () => {
    if (isRefreshingOptions) return;
    setIsRefreshingOptions(true);
    setOptionsError(null);
    try {
      const response = await api.getExperimentOptions(
        user, project, undefined, personaFolder);
      if (!response.ok) {
        setOptionsError(
          response.error ?? 'Could not read the experiment options.'
        );
        return;
      }
      applyOptions(response, true);
    } catch (exc: unknown) {
      setOptionsError(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setIsRefreshingOptions(false);
    }
  };

  // The schema owns the cast; fetch it whenever the selection changes. The
  // "New experiment" form uses it to avoid asking the user to re-pick the
  // same agents from the whole library.
  useEffect(() => {
    if (!open || !schemaPath || !hasActiveSession()) {
      setSchemaCast([]);
      setSchemaCastError(null);
      setSchemaClosedLoop(false);
      setIsLoadingSchema(false);
      return;
    }
    let cancelled = false;
    setIsLoadingSchema(true);
    setSchemaCastError(null);
    setSchemaClosedLoop(false);
    setSchemaCast([]);
    const controller = new AbortController();
    const stop = () => controller.abort();
    window.addEventListener(SESSION_ENDED_EVENT, stop);
    api
      .getExperimentSchema(
        user, project, schemaPath, controller.signal, personaFolder)
      .then(response => {
        if (cancelled || controller.signal.aborted) return;
        if (!response.ok) {
          setSchemaCastError(
            response.error ?? 'Could not read the schema cast.'
          );
          return;
        }
        setSchemaCast(response.agents ?? []);
        setSchemaClosedLoop(!!response.closed_loop);
      })
      .catch((exc: unknown) => {
        if (!cancelled && !controller.signal.aborted) {
          setSchemaCastError(
            exc instanceof Error ? exc.message : String(exc)
          );
        }
      })
      .finally(() => {
        if (!cancelled && !controller.signal.aborted) setIsLoadingSchema(false);
      });
    return () => {
      cancelled = true;
      window.removeEventListener(SESSION_ENDED_EVENT, stop);
      controller.abort();
    };
  }, [open, user, project, personaFolder, schemaPath]);

  // A topology chosen in the RDF view supplies the relevant default scenario
  // for the one-lap form too, not only for the topology form.
  useEffect(() => {
    const path = topologyDefaults?.scenario_path;
    if (!path) return;
    const title = topologyDefaults?.scenario_title || path;
    setScenarios(previous => (
      previous.some(row => row.path === path)
        ? previous
        : [...previous, { title, path, max_chars: 600 }]
    ));
    setScenarioPath(path);
    setMaxChars(600);
  }, [topologyDefaults]);

  // Re-validate the pair, debounced. A stale response never overwrites a
  // newer one; the sequence ref is what makes that true.
  useEffect(() => {
    if (!open || !hasActiveSession()) return;
    if (!scenarioPath || !schemaPath) {
      setPreview(null);
      setPreviewError(
        !scenarioPath ? 'Choose a scenario.' : 'Choose a schema canvas.'
      );
      setIsPreviewing(false);
      return;
    }
    const seq = ++previewSeqRef.current;
    const controller = new AbortController();
    const stop = () => controller.abort();
    window.addEventListener(SESSION_ENDED_EVENT, stop);
    setIsPreviewing(true);
    const handle = window.setTimeout(() => {
      api
        .previewExperiment(user, project, {
          scenario: scenarioPath,
          schema: schemaPath,
          max_chars: maxChars,
        }, controller.signal, personaFolder)
        .then(result => {
          if (seq !== previewSeqRef.current || controller.signal.aborted) return;
          setPreview(result);
          setPreviewError(result.ok ? null : (result.error ?? null));
        })
        .catch((exc: unknown) => {
          if (seq !== previewSeqRef.current || controller.signal.aborted) return;
          setPreview(null);
          setPreviewError(exc instanceof Error ? exc.message : String(exc));
        })
        .finally(() => {
          if (seq === previewSeqRef.current && !controller.signal.aborted) {
            setIsPreviewing(false);
          }
        });
    }, 250);
    return () => {
      window.removeEventListener(SESSION_ENDED_EVENT, stop);
      window.clearTimeout(handle);
      controller.abort();
    };
  }, [open, user, project, personaFolder, scenarioPath, schemaPath, maxChars]);

  // The derived overview is stale as soon as any of its inputs change.
  useEffect(() => {
    setOverviewPath(null);
    setOverviewError(null);
  }, [scenarioPath, schemaPath, maxChars]);

  useEffect(() => {
    if (!open) {
      abortRef.current?.abort();
      abortRef.current = null;
    }
  }, [open]);

  useEffect(() => {
    const stopStream = () => abortRef.current?.abort();
    window.addEventListener(SESSION_ENDED_EVENT, stopStream);
    return () => {
      window.removeEventListener(SESSION_ENDED_EVENT, stopStream);
      abortRef.current?.abort();
    };
  }, []);

  const chooseScenario = (path: string) => {
    const row = scenarios.find(scenario => scenario.path === path);
    setScenarioPath(path);
    if (row) setMaxChars(row.max_chars);
  };

  const createOverview = async () => {
    setIsCreatingOverview(true);
    setOverviewError(null);
    try {
      const result = await api.createExperimentOverview(user, project, {
        scenario: scenarioPath,
        schema: schemaPath,
        max_chars: maxChars,
      }, personaFolder);
      if (result.ok && result.path) {
        setOverviewPath(result.path);
        onLog?.(`Overview canvas: ${result.path}`);
      } else {
        const message = result.error ?? 'Could not create the overview canvas.';
        setOverviewError(message);
        onLog?.(message, 'warn');
      }
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : String(exc);
      setOverviewError(message);
      onLog?.(`Overview canvas failed: ${message}`, 'warn');
    } finally {
      setIsCreatingOverview(false);
    }
  };

  const createScenario = async (
    request: CreateScenarioRequest
  ): Promise<ScenarioResult> => {
    try {
      const result = await api.createExperimentScenario(
        user, project, request, personaFolder);
      if (!result.ok || !result.path) {
        return {
          ok: false,
          error: result.error ?? 'Could not create the scenario note.',
        };
      }
      const path = result.path;
      setScenarios(previous =>
        previous.some(row => row.path === path)
          ? previous
          : [
              ...previous,
              { title: request.topic, path, max_chars: request.max_chars },
            ]
      );
      setScenarioPath(path);
      setSchemaPath(request.schema);
      setMaxChars(request.max_chars);
      onLog?.(`Scenario note: ${path}`);
      return { ok: true, path };
    } catch (exc) {
      return {
        ok: false,
        error: exc instanceof Error ? exc.message : String(exc),
      };
    }
  };

  const bindAgent = async (
    agentId: string,
    schema: string
  ): Promise<ScenarioResult> => {
    try {
      const result = await api.bindExperimentAgent(
        user,
        project,
        agentId,
        schema,
        personaFolder
      );
      if (!result.ok || !result.path) {
        const message = result.error ?? 'Could not write the binding note.';
        onLog?.(`Binding note failed: ${message}`, 'warn');
        return { ok: false, error: message };
      }
      const path = result.path;
      setAgents(previous =>
        previous.map(agent =>
          agent.agent_id === agentId
            ? { ...agent, in_vault: true, note_path: path }
            : agent
        )
      );
      onLog?.(`Binding note: ${path}`);
      return { ok: true, path };
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : String(exc);
      onLog?.(`Binding note failed: ${message}`, 'warn');
      return { ok: false, error: message };
    }
  };

  const generateTopology = async (
    request: CreateNetworkExperimentRequest
  ): Promise<ScenarioResult & { experiment_id?: string }> => {
    try {
      const result = await api.createNetworkExperiment(
        user, project, request, personaFolder);
      if (!result.ok || !result.experiment_id) {
        const message = result.error ?? 'Could not create the topology run.';
        onLog?.(`Topology run failed: ${message}`, 'warn');
        return { ok: false, error: message };
      }
      const experimentId = result.experiment_id;
      const createdScenario = result.scenario_path;
      if (createdScenario) {
        const demo = topologies.find(
          row => row.topology === request.topology);
        setScenarios(previous => (
          previous.some(row => row.path === createdScenario)
            ? previous
            : [...previous, {
                title: demo?.scenario_title ?? request.topology,
                path: createdScenario,
                max_chars: 600,
              }]
        ));
        setScenarioPath(createdScenario);
        setMaxChars(600);
      }
      onLog?.(`Topology run ${experimentId} created.`);
      onOpenNetworkRdf?.(experimentId);
      return { ok: true, experiment_id: experimentId };
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : String(exc);
      onLog?.(`Topology run failed: ${message}`, 'warn');
      return { ok: false, error: message };
    }
  };

  const initiate = () => {
    const controller = new AbortController();
    abortRef.current = controller;
    runIdRef.current = null;
    setPhase('running');
    setTerminalText('');
    setTurns([]);
    setFinal(null);
    setLogPath('');
    setAttitudeAudit(null);
    setAttitudeEvents([]);
    setProgress('Starting…');
    setTab('telemetry');

    api
      .startExperiment(
        user,
        project,
        {
          scenario: scenarioPath,
          schema: schemaPath,
          max_chars: maxChars,
          deep_thought: deepThought,
          thinking_tier: thinkingTier,
          allow_system1_fatigue: allowSystem1Fatigue,
          measure_attitudes: measureAttitudes,
        },
        {
          onStart: event => {
            runIdRef.current = event.run_id;
            setLogPath(event.log_path);
            if (event.overview_path) setOverviewPath(event.overview_path);
            setProgress(
              `Phase A · 0/${event.cast.length} · ${event.max_chars} chars`
            );
          },
          onAppend: event => {
            setTerminalText(previous => previous + event.markdown);
          },
          onPhase: event => {
            if (event.phase === 'attitude_pre') {
              setProgress(`Pre-deliberation survey · 0/${event.total}`);
            } else if (event.phase === 'attitude_post') {
              setProgress(`Post-deliberation survey · 0/${event.total}`);
            } else {
              setProgress(
                event.phase === 'consideration'
                  ? `Phase A · ${event.index}/${event.total}`
                  : `Phase B · 0/${event.total}`
              );
            }
          },
          onTurn: event => {
            setTurns(previous => [...previous, event]);
            setProgress(
              event.phase === 'consideration'
                ? `Phase A · ${event.index}`
                : `Phase B · ${event.index}`
            );
          },
          onAttitude: event => {
            setAttitudeEvents(previous => [...previous, event]);
            setProgress(
              event.stage === 'pre'
                ? `Pre-survey · ${event.label}`
                : `Post-survey · ${event.label}`
            );
          },
          onFinal: event => {
            setPhase(event.status);
            setFinal(event);
            setAttitudeAudit(event.attitude_audit ?? null);
            setLogsRefreshSeq(seq => seq + 1);
            if (event.ok) {
              onLog?.(`Experiment complete: ${event.log_path ?? ''}`);
            } else {
              onLog?.(
                `Experiment ${event.status}: ${event.error ?? 'no error text'}`,
                'warn'
              );
            }
          },
        },
        controller.signal,
        personaFolder
      )
      .catch((exc: unknown) => {
        if (controller.signal.aborted) {
          // Closing the console aborts the client stream, so no final
          // envelope arrives. Leaving the phase at "running" would keep the
          // launcher locked on reopen; the run itself was cancelled.
          setPhase(current =>
            current === 'running' ? 'cancelled' : current
          );
          setProgress('');
          return;
        }
        const message = exc instanceof Error ? exc.message : String(exc);
        setPhase('failed');
        setProgress('');
        setTerminalText(previous => `${previous}\n[console] ${message}\n`);
        onLog?.(`Experiment failed: ${message}`, 'warn');
      })
      .finally(() => {
        if (abortRef.current === controller) abortRef.current = null;
      });
  };

  const stop = () => {
    const runId = runIdRef.current;
    if (runId) {
      void api.cancelExperiment(runId).catch(() => {
        // The final envelope reports the run's real outcome.
      });
    } else {
      abortRef.current?.abort();
    }
  };

  const close = () => {
    if (phase === 'running') {
      stop();
      abortRef.current?.abort();
    }
    onClose();
  };

  if (!open) return null;

  const tabButton = (id: string, label: string, value: Tab) => (
    <button
      key={value}
      type="button"
      id={id}
      role="tab"
      aria-selected={tab === value}
      onClick={() => setTab(value)}
      className={`rounded-md px-3 py-1.5 text-[11px] font-semibold transition-colors cursor-pointer ${
        tab === value
          ? 'bg-slate-800 text-slate-100'
          : 'text-slate-400 hover:text-slate-200'
      }`}
    >
      {label}
    </button>
  );

  /** Show a vault folder in the host file manager through the existing
   *  `/api/files/reveal` bridge; a headless host reports why it could not. */
  const revealVaultFolder = async (folder: 'Schemas' | 'Senarios') => {
    try {
      const vault = personaFolder || 'Verse/02.research_vault';
      const result = await api.revealFile(
        user, project, `${vault}/EXPERIMENTS/${folder}`);
      if (!result.ok) {
        onLog?.(
          `Could not open the ${folder} folder: `
          + `${result.error ?? 'unknown error'}`,
          'warn');
      }
    } catch (error) {
      onLog?.(
        `Could not open the ${folder} folder: `
        + `${error instanceof Error ? error.message : String(error)}`,
        'warn');
    }
  };

  return (
    <div className="fixed inset-0 z-[95] flex bg-slate-950">
      <div
        id="experiment-console"
        data-fullscreen="true"
        className="flex h-full w-full flex-col overflow-hidden bg-slate-950"
      >
        <header className="flex items-center gap-3 border-b border-slate-800 px-4 py-3">
          <FlaskConical className="h-4 w-4 text-amber-300" />
          <h2 className="text-sm font-bold text-slate-100">
            Initiate deliberation experiment
          </h2>
          <div className="ml-4 flex items-center gap-1" role="tablist">
            {tabButton('experiment-tab-setup', 'Setup', 'setup')}
            {tabButton('experiment-tab-telemetry', 'Telemetry', 'telemetry')}
            {tabButton('experiment-tab-turns', 'Turns', 'turns')}
            {tabButton('experiment-tab-logs', 'Past logs', 'logs')}
            {tabButton('experiment-tab-reports', 'Reports', 'reports')}
          </div>
          <button
            type="button"
            id="experiment-close"
            onClick={close}
            className="ml-auto flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-[11px] font-semibold text-slate-200 transition-colors hover:bg-slate-800 cursor-pointer"
          >
            <X className="h-3.5 w-3.5" />
            {phase === 'running' ? 'Stop & close' : 'Close'}
          </button>
        </header>

        <div className="min-h-0 flex-1 overflow-hidden p-4">
          {tab === 'setup' && (
            <div
              role="tabpanel"
              aria-labelledby="experiment-tab-setup"
              className="h-full overflow-auto"
            >
              <div
                id="experiment-setup-mode"
                className="mb-3 flex w-fit rounded-md border border-slate-800 bg-slate-950 p-0.5"
              >
                {([
                  ['schema', 'Schema experiment'],
                  ['deliberation', 'Multi-agent deliberation'],
                ] as const).map(([value, label]) => (
                  <button
                    key={value}
                    type="button"
                    id={`experiment-mode-${value}`}
                    aria-pressed={setupMode === value}
                    onClick={() => setSetupMode(value)}
                    className={`rounded px-2.5 py-1 text-[10px] font-semibold transition-colors cursor-pointer ${
                      setupMode === value
                        ? 'bg-slate-800 text-slate-100'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              {setupMode === 'schema' ? (
                <>
                  {optionsError && (
                    <p className="mb-3 rounded-md border border-red-500/40 bg-red-500/10 px-2 py-1.5 text-xs text-red-200">
                      {optionsError}
                    </p>
                  )}
                  <ExperimentLauncher
                scenarios={scenarios}
                schemas={schemas}
                networks={networks}
                topologies={topologies}
                topologyDefaults={topologyDefaults ?? null}
                initialMode={initialSchemaPath || studioHandoff ? 'new' : 'existing'}
                initialTopic={studioHandoff?.query || undefined}
                initialCast={studioHandoff?.agent_ids}
                schemaCast={schemaCast}
                schemaCastError={schemaCastError}
                schemaClosedLoop={schemaClosedLoop}
                isLoadingSchema={isLoadingSchema}
                onRefreshOptions={() => void refreshOptions()}
                isRefreshingOptions={isRefreshingOptions}
                agents={agents}
                scenarioPath={scenarioPath}
                schemaPath={schemaPath}
                maxChars={maxChars}
                deepThought={deepThought}
                thinkingTier={thinkingTier}
                allowSystem1Fatigue={allowSystem1Fatigue}
                measureAttitudes={measureAttitudes}
                preview={preview}
                isPreviewing={isPreviewing}
                error={previewError}
                overviewPath={overviewPath}
                isCreatingOverview={isCreatingOverview}
                overviewError={overviewError}
                onChange={next => {
                  if (next.scenarioPath !== undefined) {
                    chooseScenario(next.scenarioPath);
                  }
                  if (next.schemaPath !== undefined) {
                    setSchemaPath(next.schemaPath);
                  }
                  if (next.maxChars !== undefined) {
                    setMaxChars(next.maxChars);
                  }
                  if (next.deepThought !== undefined) {
                    setDeepThought(next.deepThought);
                  }
                  if (next.thinkingTier !== undefined) {
                    setThinkingTier(next.thinkingTier);
                  }
                  if (next.allowSystem1Fatigue !== undefined) {
                    setAllowSystem1Fatigue(next.allowSystem1Fatigue);
                  }
                  if (next.measureAttitudes !== undefined) {
                    setMeasureAttitudes(next.measureAttitudes);
                  }
                }}
                onInitiate={initiate}
                onCreateOverview={() => void createOverview()}
                onCreateScenario={createScenario}
                onBindAgent={bindAgent}
                onOpenNetworkRdf={onOpenNetworkRdf}
                onOpenNetworkCanvas={onOpenNetworkCanvas}
                onGenerateTopology={generateTopology}
                onScenarioChange={path => {
                  setScenarioPath(path);
                  setMaxChars(600);
                }}
                onRevealScenarios={() => void revealVaultFolder('Senarios')}
                onRevealSchemas={() => void revealVaultFolder('Schemas')}
                disabled={phase === 'running'}
              />
              {final && (
                <p className="mt-4 rounded-md border border-slate-800 bg-slate-900/60 px-2 py-1.5 text-[11px] text-slate-300">
                  Last run: {final.status}
                  {final.log_path ? ` · ${final.log_path}` : ''}
                </p>
              )}
                </>
              ) : (
                <DeliberationMonitor
                  user={user}
                  project={project}
                  personaFolder={personaFolder}
                  onLog={onLog}
                  diffusion={diffusion}
                  onDiffusionFinal={onDiffusionFinal}
                  onRunStarted={(canvasPath, runId) => onLog?.(
                    `Run ${runId} started; canvas ${canvasPath}`)}
                />
              )}
            </div>
          )}

          {tab === 'telemetry' && (
            <div
              role="tabpanel"
              aria-labelledby="experiment-tab-telemetry"
              className="flex h-full min-h-0 flex-col"
            >
              {phase === 'idle' ? (
                <p className="px-3 py-6 text-center text-xs text-slate-500">
                  No run yet. Start one from the Setup tab.
                </p>
              ) : (
                <ExperimentTelemetryTerminal
                  text={terminalText}
                  status={phase}
                  progress={progress}
                  logPath={logPath}
                  final={final}
                  onStop={stop}
                />
              )}
            </div>
          )}

          {tab === 'turns' && (
            <div
              role="tabpanel"
              aria-labelledby="experiment-tab-turns"
              className="flex h-full min-h-0 flex-col"
            >
              <AttitudeAuditPanel audit={attitudeAudit} events={attitudeEvents} />
              {turns.length === 0 ? (
                <p className="px-3 py-6 text-center text-xs text-slate-500">
                  No turns yet — start a run from the Setup tab.
                </p>
              ) : (
                <div
                  id="experiment-turns"
                  className="min-h-0 flex-1 space-y-2 overflow-auto pr-1"
                >
                  {turns.map((turn, position) => (
                    <ExperimentTurnCard
                      key={`${turn.phase}-${turn.index}-${position}`}
                      phase={turn.phase}
                      index={turn.index}
                      label={turn.label}
                      target={turn.target}
                      text={turn.text}
                      memory={turn.memory ?? (turn.rag ? [turn.rag] : [])}
                      metrics={turn.metrics}
                      deepThought={turn.deep_thought}
                    />
                  ))}
                </div>
              )}
            </div>
          )}

          {tab === 'logs' && (
            <div
              role="tabpanel"
              aria-labelledby="experiment-tab-logs"
              className="flex h-full min-h-0 flex-col"
            >
              <ExperimentLogBrowser
                user={user}
                project={project}
                personaFolder={personaFolder}
                refreshSeq={logsRefreshSeq}
              />
            </div>
          )}
          {tab === 'reports' && (
            <div
              role="tabpanel"
              aria-labelledby="experiment-tab-reports"
              className="flex h-full min-h-0 flex-col"
            >
              <ExperimentReports
                user={user}
                project={project}
                refreshSeq={logsRefreshSeq}
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
