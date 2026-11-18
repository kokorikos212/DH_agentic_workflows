import { useEffect, useRef, useState } from 'react';
import { FlaskConical, X } from 'lucide-react';
import { api } from '../api';
import type {
  ExperimentAgentSummary,
  ExperimentFinal,
  ExperimentOptionsResponse,
  ExperimentPreview,
  ExperimentScenarioSummary,
  ExperimentSchemaSummary,
  ExperimentTurnEvent,
} from '../api';
import ExperimentLauncher from './ExperimentLauncher';
import type {
  CreateScenarioRequest,
  ScenarioResult,
} from './ExperimentLauncher';
import ExperimentLogBrowser from './ExperimentLogBrowser';
import ExperimentReports from './ExperimentReports';
import ExperimentTelemetryTerminal from './ExperimentTelemetryTerminal';
import ExperimentTurnCard from './ExperimentTurnCard';

interface Props {
  open: boolean;
  user: string;
  project: string;
  onClose: () => void;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
}

type Phase = 'idle' | 'running' | 'complete' | 'cancelled' | 'failed';
type Tab = 'setup' | 'telemetry' | 'turns' | 'logs' | 'reports';

function pickFirstValid(
  response: ExperimentOptionsResponse
): ExperimentScenarioSummary | null {
  return (response.scenarios ?? []).find(row => !row.error) ?? null;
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
  onClose,
  onLog,
}: Props) {
  const [tab, setTab] = useState<Tab>('setup');
  const [scenarios, setScenarios] = useState<ExperimentScenarioSummary[]>([]);
  const [schemas, setSchemas] = useState<ExperimentSchemaSummary[]>([]);
  const [agents, setAgents] = useState<ExperimentAgentSummary[]>([]);
  const [optionsError, setOptionsError] = useState<string | null>(null);
  const [scenarioPath, setScenarioPath] = useState('');
  const [schemaPath, setSchemaPath] = useState('');
  const [maxChars, setMaxChars] = useState(600);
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

  // Load the pickers whenever the console opens for a project.
  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    setOptionsError(null);
    api
      .getExperimentOptions(user, project)
      .then(response => {
        if (cancelled) return;
        if (!response.ok) {
          setOptionsError(
            response.error ?? 'Could not read the experiment options.'
          );
          return;
        }
        const nextScenarios = response.scenarios ?? [];
        const nextSchemas = response.schemas ?? [];
        setScenarios(nextScenarios);
        setSchemas(nextSchemas);
        setAgents(response.agents ?? []);
        const first = pickFirstValid(response);
        setScenarioPath(first?.path ?? '');
        setSchemaPath(nextSchemas[0]?.path ?? '');
        setMaxChars(first?.max_chars ?? 600);
      })
      .catch((exc: unknown) => {
        if (!cancelled) {
          setOptionsError(exc instanceof Error ? exc.message : String(exc));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [open, user, project]);

  // Re-validate the pair, debounced. A stale response never overwrites a
  // newer one; the sequence ref is what makes that true.
  useEffect(() => {
    if (!open) return;
    if (!scenarioPath || !schemaPath) {
      setPreview(null);
      setPreviewError(
        !scenarioPath ? 'Choose a scenario.' : 'Choose a schema canvas.'
      );
      setIsPreviewing(false);
      return;
    }
    const seq = ++previewSeqRef.current;
    setIsPreviewing(true);
    const handle = window.setTimeout(() => {
      api
        .previewExperiment(user, project, {
          scenario: scenarioPath,
          schema: schemaPath,
          max_chars: maxChars,
        })
        .then(result => {
          if (seq !== previewSeqRef.current) return;
          setPreview(result);
          setPreviewError(result.ok ? null : (result.error ?? null));
        })
        .catch((exc: unknown) => {
          if (seq !== previewSeqRef.current) return;
          setPreview(null);
          setPreviewError(exc instanceof Error ? exc.message : String(exc));
        })
        .finally(() => {
          if (seq === previewSeqRef.current) setIsPreviewing(false);
        });
    }, 250);
    return () => window.clearTimeout(handle);
  }, [open, user, project, scenarioPath, schemaPath, maxChars]);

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

  useEffect(
    () => () => {
      abortRef.current?.abort();
    },
    []
  );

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
      });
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
      const result = await api.createExperimentScenario(user, project, request);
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
        schema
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

  const initiate = () => {
    const controller = new AbortController();
    abortRef.current = controller;
    runIdRef.current = null;
    setPhase('running');
    setTerminalText('');
    setTurns([]);
    setFinal(null);
    setLogPath('');
    setProgress('Starting…');
    setTab('telemetry');

    api
      .startExperiment(
        user,
        project,
        { scenario: scenarioPath, schema: schemaPath, max_chars: maxChars },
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
            setProgress(
              event.phase === 'consideration'
                ? `Phase A · ${event.index}/${event.total}`
                : `Phase B · 0/${event.total}`
            );
          },
          onTurn: event => {
            setTurns(previous => [...previous, event]);
            setProgress(
              event.phase === 'consideration'
                ? `Phase A · ${event.index}`
                : `Phase B · ${event.index}`
            );
          },
          onFinal: event => {
            setPhase(event.status);
            setFinal(event);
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
        controller.signal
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
      const result = await api.revealFile(
        user, project, `Verse/02.research_vault/EXPERIMENTS/${folder}`);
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
    <div className="fixed inset-0 z-[95] flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm">
      <div className="flex h-[85vh] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-slate-800 bg-slate-950 shadow-2xl">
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
              {optionsError && (
                <p className="mb-3 rounded-md border border-red-500/40 bg-red-500/10 px-2 py-1.5 text-xs text-red-200">
                  {optionsError}
                </p>
              )}
              <ExperimentLauncher
                scenarios={scenarios}
                schemas={schemas}
                agents={agents}
                scenarioPath={scenarioPath}
                schemaPath={schemaPath}
                maxChars={maxChars}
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
                }}
                onInitiate={initiate}
                onCreateOverview={() => void createOverview()}
                onCreateScenario={createScenario}
                onBindAgent={bindAgent}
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
