import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  BadgeCheck,
  Database,
  FolderOpen,
  Loader2,
  Play,
  Square,
  Users,
} from 'lucide-react';

import {
  api,
  readDeliberationApopsis,
  readDeliberationManifest,
  type ApopsisLiveEvent,
  type DeliberationApopsisRead,
  type DeliberationApopsisScore,
  type DeliberationFinal,
  type DeliberationManifest,
  type DeliberationMemoryRetrieval,
  type DeliberationPreview,
  type DeliberationRequest,
  type DeliberationStart,
  type DeliberationTurnRecord,
  type ExperimentAttitudeAudit,
  type NetworkDiffusionFinal,
  type NetworkDiffusionRequest,
  type NetworkDiffusionStart,
  type OnDisconnect,
  type ObserverRoster,
  type TokenAccounting,
  type TopologyDefaults,
} from '../api';
import { SESSION_ENDED_EVENT, hasActiveSession } from '../apiConfig';
import ApopsisLiveView, {
  type ApopsisLiveViewStatus,
} from './ApopsisLiveView';
import AttitudeAuditPanel from './AttitudeAuditPanel';
import DeliberationApopsisPanel from './DeliberationApopsisPanel';
import DeliberationTurnCard from './DeliberationTurnCard';
import { domSafe } from './domSafe';

/** One request from the host to prefill and start a network diffusion.
 *
 * ``seq`` changes on every click, so asking for the same topology twice still
 * resets the form and starts a fresh run. */
export interface DiffusionLaunch {
  seq: number;
  defaults: TopologyDefaults;
  scheme: string;
  maxChars: number;
  autoStart?: boolean;
}

export interface DeliberationMonitorProps {
  user: string;
  project: string;
  personaFolder?: string;
  onRunStarted?: (canvasPath: string, runId: string) => void;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
  /** When set, the panel runs a live network diffusion instead of a scheme. */
  diffusion?: DiffusionLaunch | null;
  /** Called with the terminal diffusion envelope after the run is written. */
  onDiffusionFinal?: (final: NetworkDiffusionFinal) => void;
}

const DEFAULT_SCHEME = 'EXPERIMENTS/Schemas/duet_scheme.md';
const DEFAULT_DIFFUSION_MAX_CHARS = 600;

type Status = 'idle' | 'running' | 'completed' | 'stopped' | 'failed'
  | 'rejected';

const SELECT =
  'rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs '
  + 'text-slate-100 focus:border-fuchsia-500/60 focus:outline-none';

const FIELD_LABEL =
  'mb-1 block text-[10px] font-mono uppercase tracking-wider text-slate-500';

/** Run form plus the live monitor for one deliberation.
 *
 * The panel owns exactly one run at a time; Start is inert while that run is
 * live. `memory_enabled` is sent on both the preview and the run so the
 * ablation shown before Start is the one the server actually receives. */
export default function DeliberationMonitor({
  user,
  project,
  personaFolder,
  onRunStarted,
  onLog,
  diffusion,
  onDiffusionFinal,
}: DeliberationMonitorProps) {
  const [topic, setTopic] = useState('');
  const [scheme, setScheme] = useState(DEFAULT_SCHEME);
  const [maxChars, setMaxChars] = useState(100);
  // Diffusion-only controls. They are separate from the deliberation form so
  // switching modes never overwrites a scheme run's own maximum length.
  const [diffusionMode, setDiffusionMode] = useState(Boolean(diffusion));
  const [diffusionRounds, setDiffusionRounds] = useState(3);
  const [diffusionSendProb, setDiffusionSendProb] = useState(0.5);
  const [diffusionSpyDegree, setDiffusionSpyDegree] = useState(2);
  const [diffusionTopic, setDiffusionTopic] = useState('');
  const [diffusionCanary, setDiffusionCanary] = useState('');
  const [diffusionMemoryEnabled, setDiffusionMemoryEnabled] = useState(true);
  const [diffusionTemperature, setDiffusionTemperature] = useState(0.35);
  const [diffusionTopology, setDiffusionTopology] = useState('');
  const [diffusionExperiment, setDiffusionExperiment] = useState('');
  const [diffusionSummary, setDiffusionSummary] =
    useState<NetworkDiffusionFinal['summary'] | null>(null);
  const [diffusionSpeaker, setDiffusionSpeaker] = useState<string | null>(null);
  const [diffusionPhase, setDiffusionPhase] = useState<string | null>(null);
  const lastLaunchSeqRef = useRef(0);
  const [observerRoster, setObserverRoster] = useState<ObserverRoster>('scheme');
  const [onDisconnect, setOnDisconnect] = useState<OnDisconnect>('stop');
  const [tokenAccounting, setTokenAccounting] =
    useState<TokenAccounting>('strict');
  const [memoryEnabled, setMemoryEnabled] = useState(true);

  const [preview, setPreview] = useState<DeliberationPreview | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [isPreviewing, setIsPreviewing] = useState(false);

  const [start, setStart] = useState<DeliberationStart | null>(null);
  const [turns, setTurns] = useState<DeliberationTurnRecord[]>([]);
  const [final, setFinal] = useState<DeliberationFinal | null>(null);
  const [diffusionAttitudeAudit, setDiffusionAttitudeAudit] =
    useState<ExperimentAttitudeAudit | null>(null);
  const [status, setStatus] = useState<Status>('idle');
  const [runError, setRunError] = useState<string | null>(null);
  const startRef = useRef<DeliberationStart | null>(null);

  useEffect(() => {
    if (status === 'running' || status === 'completed'
        || status === 'stopped') {
      setShowSettings(false);
    }
  }, [status]);

  const [manifest, setManifest] = useState<DeliberationManifest | null>(null);
  const [manifestError, setManifestError] = useState<string | null>(null);
  const [manifestPending, setManifestPending] = useState(false);
  // One read at a time: a later turn must never overwrite an earlier one's
  // manifest with an older snapshot.
  const manifestQueueRef = useRef<Promise<void>>(Promise.resolve());
  const [apopsis, setApopsis] = useState<DeliberationApopsisRead | null>(null);
  // The newest live snapshot; one Apopsis event arrives per committed turn
  // and a final settle arrives just before `final`.
  const [apopsisLive, setApopsisLive] = useState<ApopsisLiveEvent | null>(null);
  const [liveEnabled, setLiveEnabled] = useState(true);
  const [pane, setPane] = useState<'apopsis' | 'provenance' | 'turns'>(
    'apopsis');
  // Settings are the central Setup surface; once a run has started, the live
  // view takes the full width and Settings can be reopened from the header.
  const [showSettings, setShowSettings] = useState(true);
  // Apopsis files are written by the CLI/campaign after (or beside) the run;
  // a serialized read keeps a late response from an old run out of the next.
  const apopsisQueueRef = useRef<Promise<void>>(Promise.resolve());
  // The run stream's controller. Unmounting the studio (a screen switch, a
  // project change) must cancel the run, not leave it spending tokens with
  // no reader.
  const abortRef = useRef<AbortController | null>(null);

  const diffusionModeRef = useRef(false);
  useEffect(() => {
    diffusionModeRef.current = diffusionMode;
  }, [diffusionMode]);

  useEffect(() => {
    const abortRun = () => abortRef.current?.abort();
    window.addEventListener(SESSION_ENDED_EVENT, abortRun);
    return () => {
      window.removeEventListener(SESSION_ENDED_EVENT, abortRun);
      const runId = startRef.current?.run_id;
      // After logout/expiry the token is gone; do not fire a cancel request
      // that can only 401. A normal unmount (screen/project switch) still
      // cancels the server-side run.
      if (runId && hasActiveSession()) {
        if (diffusionModeRef.current) {
          void api.cancelExperiment(runId).catch(() => undefined);
        } else {
          void api.cancelDeliberation(runId).catch(() => undefined);
        }
      }
      abortRef.current?.abort();
    };
  }, []);

  const request = (): DeliberationRequest => ({
    topic: topic.trim(),
    scheme: scheme.trim(),
    max_chars: maxChars,
    observer_roster: observerRoster,
    on_disconnect: onDisconnect,
    token_accounting: tokenAccounting,
    memory_enabled: memoryEnabled,
    apopsis_live: liveEnabled,
  });

  // Debounced preview: the roster, turn plan and resolved memory flag come
  // from the server before anything is written. A diffusion request has its
  // graph defaults from the RDF view instead, so there is nothing to preview.
  useEffect(() => {
    if (diffusion) return;
    if (!user || !project) {
      setPreview(null);
      setPreviewError('Choose a user and project before previewing a run.');
      return;
    }
    if (!hasActiveSession()) {
      setPreview(null);
      setIsPreviewing(false);
      return;
    }
    let cancelled = false;
    const controller = new AbortController();
    const stop = () => controller.abort();
    window.addEventListener(SESSION_ENDED_EVENT, stop);
    const timer = window.setTimeout(() => {
      setIsPreviewing(true);
      api.previewDeliberation(user, project, {
        topic: topic.trim(),
        scheme: scheme.trim(),
        max_chars: maxChars,
        observer_roster: observerRoster,
        on_disconnect: onDisconnect,
        token_accounting: tokenAccounting,
        memory_enabled: memoryEnabled,
        apopsis_live: liveEnabled,
      }, controller.signal, personaFolder).then(result => {
        if (cancelled || controller.signal.aborted) return;
        if (result.ok) {
          setPreview(result);
          setPreviewError(null);
        } else {
          setPreview(null);
          setPreviewError(result.error || 'The server refused the preview.');
        }
      }).catch(error => {
        if (cancelled || controller.signal.aborted) return;
        setPreview(null);
        setPreviewError(
          error instanceof Error ? error.message : String(error));
      }).finally(() => {
        if (!cancelled && !controller.signal.aborted) setIsPreviewing(false);
      });
    }, 400);
    return () => {
      cancelled = true;
      window.removeEventListener(SESSION_ENDED_EVENT, stop);
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [user, project, personaFolder, topic, scheme, maxChars, observerRoster,
      onDisconnect, tokenAccounting, memoryEnabled, liveEnabled, diffusion]);

  const requestManifest = (runDir: string) => {
    if (diffusionModeRef.current) return;
    if (!user || !project || !runDir) return;
    manifestQueueRef.current = manifestQueueRef.current.then(async () => {
      const result = await readDeliberationManifest(
        user, project, runDir, personaFolder);
      // Ownership, not just ordering: a read from the previous run that was
      // still in flight when this one started must never set this run's
      // provenance. `begin` nulls the ref before the new start arrives.
      if (startRef.current?.run_dir !== runDir) return;
      if (result.state === 'ok') {
        setManifest(result.manifest);
        setManifestError(null);
        setManifestPending(false);
      } else if (result.state === 'pending') {
        // The engine has not flushed its first manifest yet. Keep the last
        // good value and retry on the next turn/final without an error.
        setManifestPending(true);
      } else {
        setManifestPending(false);
        setManifestError(result.error);
      }
    });
  };

  /** Show one vault folder in the host's file manager (the existing
   *  `/api/files/reveal` bridge). On a headless host the server reports that
   *  no opener is available; the message is logged instead of pretending. */
  const revealFolder = async (folder: 'Schemas' | 'Senarios') => {
    if (!user || !project) return;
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

  const requestApopsis = (runDir: string) => {
    if (diffusionModeRef.current) return;
    if (!user || !project || !runDir) return;
    apopsisQueueRef.current = apopsisQueueRef.current.then(async () => {
      const result = await readDeliberationApopsis(
        user, project, runDir, personaFolder);
      if (startRef.current?.run_dir !== runDir) return;
      setApopsis(result);
    });
  };

  const begin = async () => {
    if (!user || !project || !topic.trim() || status === 'running') return;
    const body = request();
    setStart(null);
    startRef.current = null;
    setTurns([]);
    setFinal(null);
    setDiffusionAttitudeAudit(null);
    setRunError(null);
    setManifest(null);
    setManifestError(null);
    setManifestPending(false);
    setApopsis(null);
    setApopsisLive(null);
    setPane(liveEnabled ? 'apopsis' : 'provenance');
    setStatus('running');
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      await api.startDeliberation(user, project, body, {
        onStart: event => {
          startRef.current = event;
          setStart(event);
          setPane(
            (event.options.apopsis_live ?? liveEnabled)
              ? 'apopsis' : 'provenance');
          setStatus('running');
          onRunStarted?.(event.canvas_path, event.run_id);
          onLog?.(
            `Deliberation run ${event.run_id} started (memory `
            + `${event.options.memory_enabled ? 'on' : 'off'}).`);
          requestManifest(event.run_dir);
          requestApopsis(event.run_dir);
        },
        onTurn: record => {
          setTurns(previous => (
            previous.some(row => row.turn.index === record.turn.index)
              ? previous
              : [...previous, record]
          ));
          const runDir = startRef.current?.run_dir;
          if (runDir) requestManifest(runDir);
          if (runDir
              && startRef.current?.turn_plan.length === record.turn.index) {
            requestApopsis(runDir);
          }
        },
        onApopsis: event => {
          setApopsisLive(event);
        },
        onFinal: event => {
          setFinal(event);
          setStatus(
            !event.ok && !startRef.current ? 'rejected' : event.status);
          if (!event.ok && event.error) setRunError(event.error);
          const runDir = startRef.current?.run_dir;
          if (runDir) requestManifest(runDir);
          if (runDir) requestApopsis(runDir);
          onLog?.(
            `Deliberation run ${event.run_id ?? '(none)'} `
            + `${event.ok ? event.status : 'refused'}.`,
            event.ok ? 'info' : 'warn');
          if (abortRef.current === controller) abortRef.current = null;
        },
      }, controller.signal, personaFolder);
    } catch (error) {
      if (abortRef.current === controller) abortRef.current = null;
      setStatus(previous => (
        previous === 'running' ? 'failed' : previous));
      setRunError(error instanceof Error ? error.message : String(error));
    }
  };

  /** Start the selected topology's live diffusion with real provider calls. */
  const runDiffusion = async (launch: DiffusionLaunch, fromForm: boolean) => {
    const failBeforeStart = (message: string) => {
      setRunError(message);
      onDiffusionFinal?.({
        type: 'final',
        ok: false,
        status: 'failed',
        turns_completed: 0,
        error: message,
        warnings: [],
      });
    };
    if (!user || !project) {
      failBeforeStart(
        'Choose a user and project before starting a diffusion.');
      return;
    }
    if (status === 'running') return;
    const defaults = launch.defaults;
    const params = defaults.params ?? {};
    const topology = defaults.topology;
    const seedPassage = (
      fromForm ? diffusionTopic : defaults.seed_passage
    ).trim();
    const canary = (
      fromForm ? diffusionCanary : defaults.canary_phrase
    ).trim();
    if (!seedPassage || !canary) {
      failBeforeStart(
        'The seed passage and the canary phrase are required.');
      return;
    }
    const numberParam = (key: string, fallback: number): number => {
      const value = Number(params[key]);
      return Number.isFinite(value) ? value : fallback;
    };
    const request: NetworkDiffusionRequest = {
      topology,
      num_agents: defaults.num_agents,
      seed: defaults.seed,
      rounds: fromForm ? diffusionRounds : defaults.rounds,
      send_prob: fromForm ? diffusionSendProb : defaults.send_prob,
      spy_degree: fromForm ? diffusionSpyDegree : defaults.spy_degree,
      seed_passage: seedPassage,
      canary_phrase: canary,
      scheme: (
        (fromForm ? scheme : launch.scheme) || DEFAULT_SCHEME
      ).trim() || DEFAULT_SCHEME,
      max_chars: fromForm
        ? maxChars
        : (launch.maxChars || DEFAULT_DIFFUSION_MAX_CHARS),
      apopsis_live: fromForm ? liveEnabled : true,
      memory_enabled: fromForm ? diffusionMemoryEnabled : true,
      temperature: fromForm ? diffusionTemperature : 0.35,
      ...(topology === 'small_world'
        ? {
            k: numberParam('k', 4),
            rewire_prob: numberParam('rewire_prob', 0.15),
          }
        : {}),
      ...(topology === 'scale_free'
        ? { m_edges: numberParam('m_edges', 2) }
        : {}),
      ...(topology === 'modular'
        ? {
            num_clusters: numberParam('num_clusters', 2),
            intra_cluster_prob: numberParam('intra_cluster_prob', 0.75),
            inter_cluster_prob: numberParam('inter_cluster_prob', 0.05),
          }
        : {}),
    };

    setDiffusionMode(true);
    setStart(null);
    startRef.current = null;
    setTurns([]);
    setFinal(null);
    setDiffusionAttitudeAudit(null);
    setRunError(null);
    setManifest(null);
    setManifestError(null);
    setManifestPending(false);
    setApopsis(null);
    setApopsisLive(null);
    setDiffusionSummary(null);
    setDiffusionExperiment('');
    setDiffusionSpeaker(null);
    setDiffusionPhase(null);
    setPane('apopsis');
    setStatus('running');
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      await api.startNetworkDiffusion(user, project, request, {
        onStatus: event => {
          setDiffusionPhase(event.phase);
        },
        onStart: event => {
          setDiffusionPhase(null);
          startRef.current = event;
          setStart(event);
          setDiffusionExperiment(event.experiment_id ?? event.run_id);
          setDiffusionTopology(
            event.topology_label ?? event.topology ?? topology);
          setStatus('running');
          setPane(
            (event.options.apopsis_live ?? liveEnabled)
              ? 'apopsis' : 'turns');
          onRunStarted?.(event.canvas_path, event.run_id);
          onLog?.(
            `Live diffusion ${event.run_id} started on `
            + `${event.topology_label ?? topology}.`);
        },
        onTurnStart: event => {
          setDiffusionPhase(null);
          setDiffusionSpeaker(event.label || event.speaker);
        },
        onTurn: record => {
          setTurns(previous => (
            previous.some(row => row.turn.index === record.turn.index)
              ? previous
              : [...previous, record]
          ));
          setDiffusionSpeaker(null);
        },
        onApopsis: event => {
          setApopsisLive(event);
        },
        onFinal: event => {
          setDiffusionPhase(null);
          setFinal(event);
          setDiffusionAttitudeAudit(event.attitude_audit ?? null);
          setDiffusionSummary(event.summary ?? null);
          setStatus(
            !event.ok && !startRef.current ? 'rejected' : event.status);
          if (!event.ok && event.error) setRunError(event.error);
          onDiffusionFinal?.(event);
          onLog?.(
            `Live diffusion ${event.run_id ?? '(none)'} `
            + `${event.ok ? event.status : 'failed'}.`,
            event.ok ? 'info' : 'warn');
          if (abortRef.current === controller) abortRef.current = null;
        },
      }, controller.signal, personaFolder);
    } catch (error) {
      if (abortRef.current === controller) abortRef.current = null;
      setDiffusionPhase(null);
      if (controller.signal.aborted) {
        setStatus(previous => (
          previous === 'running' ? 'stopped' : previous));
        return;
      }
      setStatus(previous => (
        previous === 'running' ? 'failed' : previous));
      const message = error instanceof Error ? error.message : String(error);
      setRunError(message);
      onDiffusionFinal?.({
        type: 'final',
        ok: false,
        status: 'failed',
        turns_completed: 0,
        error: message,
        warnings: [],
      });
    }
  };

  // The host's Start diffusion bumps `seq`; prefill and start exactly once
  // per request, even if React runs the effect twice in development.
  useEffect(() => {
    if (!diffusion) {
      diffusionModeRef.current = false;
      setDiffusionMode(false);
      return;
    }
    if (lastLaunchSeqRef.current === diffusion.seq) return;
    lastLaunchSeqRef.current = diffusion.seq;
    diffusionModeRef.current = true;
    setDiffusionMode(true);
    setDiffusionTopic(diffusion.defaults.seed_passage);
    setDiffusionCanary(diffusion.defaults.canary_phrase);
    setDiffusionRounds(diffusion.defaults.rounds);
    setDiffusionSendProb(diffusion.defaults.send_prob);
    setDiffusionSpyDegree(diffusion.defaults.spy_degree);
    setDiffusionTopology(
      diffusion.defaults.label ?? diffusion.defaults.topology);
    setDiffusionExperiment('');
    setDiffusionSummary(null);
    setScheme(diffusion.scheme || DEFAULT_SCHEME);
    setMaxChars(diffusion.maxChars || DEFAULT_DIFFUSION_MAX_CHARS);
    setLiveEnabled(true);
    setDiffusionMemoryEnabled(true);
    setDiffusionTemperature(0);
    if (diffusion.autoStart !== false) {
      void runDiffusion(diffusion, false);
    }
    // ``runDiffusion`` reads the launch argument, so it does not need to be a
    // dependency; the seq guard is the intended trigger.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [diffusion]);

  const stop = async () => {
    const current = startRef.current;
    if (!current || status !== 'running') return;
    try {
      if (diffusionMode) {
        await api.cancelExperiment(current.run_id);
      } else {
        await api.cancelDeliberation(current.run_id);
      }
    } catch (error) {
      setRunError(error instanceof Error ? error.message : String(error));
    }
  };


  // `run.json` is the only place the retrieval ids and the digest live. The
  // pair (turn_index, agent_id) is unique: the active speaker is excluded
  // from that turn's observer wall, so one persona never appears twice.
  const { activeByTurn, observersByTurn } = useMemo(() => {
    const active = new Map<string, DeliberationMemoryRetrieval[]>();
    const observers = new Map<number, DeliberationMemoryRetrieval[]>();
    for (const item of manifest?.memory?.retrievals ?? []) {
      if (item.role === 'observer') {
        observers.set(item.turn, [...(observers.get(item.turn) ?? []), item]);
      } else {
        const key = `${item.turn}:${item.agent_id}`;
        active.set(key, [...(active.get(key) ?? []), item]);
      }
    }
    return { activeByTurn: active, observersByTurn: observers };
  }, [manifest]);

  // Scores are joined by turn index only for the monitor's own turn cards;
  // unmatched service rows never become a turn chip.
  const apopsisScoresByTurn = useMemo(() => {
    const map = new Map<number, DeliberationApopsisScore>();
    if (apopsis?.state === 'ok' && apopsis.scores) {
      for (const score of apopsis.scores.scores) {
        map.set(score.turn_index, score);
      }
    }
    return map;
  }, [apopsis]);

  const liveScoresByTurn = useMemo(() => {
    const map = new Map<
      number, {
        acceptance?: number | null;
        quality?: number | null;
        vote_count?: number;
        status?: 'voted' | 'unvoted';
      }
    >();
    for (const position of apopsisLive?.snapshot.positions ?? []) {
      map.set(position.turn_index, {
        acceptance: position.acceptance,
        quality: position.quality,
        vote_count: position.vote_count,
        status: position.status,
      });
    }
    return map;
  }, [apopsisLive]);

  const liveForRun = start?.options.apopsis_live
    ?? (final ? false : liveEnabled);
  const liveStatus: ApopsisLiveViewStatus = !liveForRun
    ? 'off'
    : apopsisLive?.status ?? (status === 'failed' ? 'failed' : 'waiting');
  const liveSource = apopsisLive?.source ?? null;
  const liveWarnings = apopsisLive?.warnings ?? [];

  const rosterRows = manifest?.roster?.agents ?? start?.roster.agents ?? [];
  const digest = manifest?.memory?.snapshot_digest ?? '';
  const memoryOn = start?.options.memory_enabled ?? manifest?.memory?.enabled;
  // The prop is the authority for mode, not a state update that lands one
  // frame later: the panel must render its diffusion form on the same commit
  // the host opens it.
  const liveMode = diffusionMode || Boolean(diffusion);
  const provenancePlaceholder = liveMode
    ? 'The roster and model settings are frozen at start; the network '
      + 'manifest is written when the diffusion finishes.'
    : manifest
      ? null
      : manifestPending
        ? 'provenance pending…'
        : manifestError
          ? 'provenance unavailable'
          : 'reading run.json…';

  const startDisabled = !user || !project || status === 'running'
    || (liveMode
      ? !diffusionTopic.trim() || !diffusionCanary.trim()
      : !topic.trim());
  const memoryLabel = preview
    ? (preview.memory_enabled ? 'Memory on' : 'Memory off')
    : 'Memory —';

  return (
    <section
      id="deliberation-monitor"
      data-run-id={start?.run_id ?? ''}
      data-run-dir={start?.run_dir ?? ''}
      className="rounded-xl border border-fuchsia-900/50 bg-slate-900 p-4"
    >
      <header className="flex flex-wrap items-center gap-2 border-b border-slate-800 pb-2">
        <span className="flex h-7 w-7 items-center justify-center rounded-lg border border-fuchsia-500/30 bg-fuchsia-500/10">
          <Users className="h-3.5 w-3.5 text-fuchsia-300" />
        </span>
        <div className="min-w-0">
          <h2 className="text-sm font-semibold text-white">
            {liveMode ? 'Network diffusion' : 'Multi-agent deliberation'}
          </h2>
          <p className="text-[10px] font-mono text-slate-500">
            {liveMode
              ? `${diffusionTopology || 'topology'}`
                + (diffusionExperiment
                  ? ` · ${diffusionExperiment}` : '')
                + ` · ${user || '—'} / ${project || '—'}`
              : `${user || '—'} / ${project || '—'}`}
          </p>
        </div>
        <div className="ml-auto flex items-center gap-1.5">
          {!showSettings && (
            <button
              id="deliberation-settings-toggle"
              type="button"
              onClick={() => setShowSettings(true)}
              className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-[10px] font-semibold text-slate-300 transition-colors hover:bg-slate-800 hover:text-white cursor-pointer"
            >
              Settings
            </button>
          )}
          <span
            id="deliberation-status"
            data-status={status}
            className={`rounded-full border px-2 py-0.5 text-[10px] font-mono ${
              status === 'running'
                ? 'border-amber-500/40 bg-amber-500/10 text-amber-300'
                : status === 'completed'
                  ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                  : status === 'failed' || status === 'rejected'
                    ? 'border-rose-500/40 bg-rose-500/10 text-rose-300'
                    : 'border-slate-700 bg-slate-950 text-slate-400'
            }`}
          >
            {status}
          </span>
        </div>
      </header>

      <div
        className={`mt-3 grid grid-cols-1 gap-3 ${
          showSettings ? 'xl:grid-cols-12' : ''
        }`}
      >
        {showSettings && (liveMode ? (
          <div className="xl:col-span-5">
            <div className="rounded-lg border border-amber-500/30 bg-amber-500/5 px-2 py-1.5 text-[10px] font-mono text-amber-200">
              {diffusionTopology || 'topology'}
              {diffusionExperiment ? ` · ${diffusionExperiment}` : ''}
              {' · live reactions + Apopsis'}
            </div>

            <label
              className={FIELD_LABEL + ' mt-2'}
              htmlFor="diffusion-topic"
            >
              Seed passage
            </label>
            <textarea
              id="diffusion-topic"
              data-diffusion-field="seed-passage"
              value={diffusionTopic}
              onChange={event => setDiffusionTopic(event.target.value)}
              rows={3}
              placeholder="The passage the Spy plants."
              className="w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-100 placeholder:text-slate-600 focus:border-fuchsia-500/60 focus:outline-none"
            />

            <label
              className={FIELD_LABEL + ' mt-2'}
              htmlFor="diffusion-canary"
            >
              Canary phrase
            </label>
            <input
              id="diffusion-canary"
              data-diffusion-field="canary"
              value={diffusionCanary}
              onChange={event => setDiffusionCanary(event.target.value)}
              className="w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-[11px] font-mono text-slate-100 focus:border-fuchsia-500/60 focus:outline-none"
            />

            <label
              className={FIELD_LABEL + ' mt-2'}
              htmlFor="diffusion-scheme"
            >
              Scheme note (round moves)
            </label>
            <div className="flex items-center gap-1.5">
              <input
                id="diffusion-scheme"
                data-diffusion-field="scheme"
                value={scheme}
                onChange={event => setScheme(event.target.value)}
                className="min-w-0 flex-1 rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-[11px] font-mono text-slate-100 focus:border-fuchsia-500/60 focus:outline-none"
              />
              <button
                id="diffusion-open-schemas"
                type="button"
                onClick={() => void revealFolder('Schemas')}
                title="Open the Schemas folder in the system explorer"
                aria-label="Open the Schemas folder in the system explorer"
                className="flex h-[30px] w-[30px] shrink-0 items-center justify-center rounded-md border border-slate-700 bg-slate-950 text-slate-300 transition-colors hover:bg-slate-800 hover:text-white cursor-pointer"
              >
                <FolderOpen className="h-3.5 w-3.5" />
              </button>
            </div>

            <div className="mt-2 grid grid-cols-2 gap-2">
              <div>
                <label className={FIELD_LABEL} htmlFor="diffusion-rounds">
                  Rounds
                </label>
                <input
                  id="diffusion-rounds"
                  data-diffusion-field="rounds"
                  type="number"
                  min={1}
                  max={12}
                  value={diffusionRounds}
                  onChange={event => setDiffusionRounds(
                    Math.max(1, Math.min(12, Number(event.target.value) || 1)))}
                  className={SELECT + ' w-full'}
                />
              </div>
              <div>
                <label className={FIELD_LABEL} htmlFor="diffusion-send-prob">
                  Send probability
                </label>
                <input
                  id="diffusion-send-prob"
                  data-diffusion-field="send-prob"
                  type="number"
                  min={0}
                  max={1}
                  step={0.05}
                  value={diffusionSendProb}
                  onChange={event => setDiffusionSendProb(
                    Math.max(0, Math.min(1, Number(event.target.value) || 0)))}
                  className={SELECT + ' w-full'}
                />
              </div>
              <div>
                <label className={FIELD_LABEL} htmlFor="diffusion-temperature">
                  Temperature
                </label>
                <input
                  id="diffusion-temperature"
                  data-diffusion-field="temperature"
                  type="number"
                  min={0}
                  max={2}
                  step={0.1}
                  value={diffusionTemperature}
                  onChange={event => setDiffusionTemperature(
                    Math.max(0, Math.min(2, Number(event.target.value) || 0)))}
                  className={SELECT + ' w-full'}
                />
              </div>
              <div>
                <label className={FIELD_LABEL} htmlFor="diffusion-spy-degree">
                  Spy neighbours
                </label>
                <input
                  id="diffusion-spy-degree"
                  data-diffusion-field="spy-degree"
                  type="number"
                  min={1}
                  value={diffusionSpyDegree}
                  onChange={event => setDiffusionSpyDegree(
                    Math.max(1, Number(event.target.value) || 1))}
                  className={SELECT + ' w-full'}
                />
              </div>
              <div>
                <label className={FIELD_LABEL} htmlFor="diffusion-max-chars">
                  Max chars
                </label>
                <input
                  id="diffusion-max-chars"
                  data-diffusion-field="max-chars"
                  type="number"
                  min={20}
                  max={2000}
                  value={maxChars}
                  onChange={event => setMaxChars(
                    Math.max(20, Math.min(2000, Number(event.target.value) || 20)))}
                  className={SELECT + ' w-full'}
                />
              </div>
            </div>

            <label
              htmlFor="diffusion-apopsis-live-toggle"
              className="mt-2 flex cursor-pointer items-start gap-2 rounded-lg border border-cyan-500/30 bg-cyan-500/5 p-2"
            >
              <input
                id="diffusion-apopsis-live-toggle"
                data-diffusion-field="apopsis-live"
                type="checkbox"
                checked={liveEnabled}
                onChange={event => setLiveEnabled(event.target.checked)}
                className="mt-0.5 h-3.5 w-3.5 accent-cyan-500"
              />
              <span>
                <span className="block text-xs font-semibold text-cyan-200">
                  Live Apopsis scoring
                </span>
                <span className="block text-[10px] text-slate-500">
                  Score every delivered passage with the local s-mDiCE engine
                  as the stream commits it.
                </span>
              </span>
            </label>

            <label
              htmlFor="diffusion-memory-enabled"
              className="mt-2 flex cursor-pointer items-start gap-2 rounded-lg border border-sky-500/30 bg-sky-500/5 p-2"
            >
              <input
                id="diffusion-memory-enabled"
                data-diffusion-field="memory-enabled"
                type="checkbox"
                checked={diffusionMemoryEnabled}
                onChange={event => setDiffusionMemoryEnabled(event.target.checked)}
                className="mt-0.5 h-3.5 w-3.5 accent-sky-500"
              />
              <span>
                <span className="block text-xs font-semibold text-sky-200">
                  Ground in Personal Belief Archive (RAG)
                </span>
                <span className="block text-[10px] text-slate-500">
                  Retrieve each sender’s archived beliefs for its passage; the
                  retrieval chips appear on the turn cards.
                </span>
              </span>
            </label>

            <div className="mt-3 flex flex-wrap items-center gap-2">
              <button
                id="diffusion-start"
                type="button"
                onClick={() => {
                  if (diffusion) void runDiffusion(diffusion, true);
                }}
                disabled={startDisabled || !diffusion}
                className="flex items-center gap-1.5 rounded-md bg-amber-500 px-3 py-1.5 text-xs font-bold text-slate-950 transition-colors hover:bg-amber-400 disabled:cursor-not-allowed disabled:bg-slate-800 disabled:text-slate-500"
              >
                <Play className="h-3 w-3" />
                <span>Start diffusion</span>
              </button>
              <button
                id="diffusion-stop"
                type="button"
                onClick={() => void stop()}
                disabled={status !== 'running' || !start}
                className="flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-semibold text-slate-200 transition-colors hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Square className="h-3 w-3" />
                <span>Stop</span>
              </button>
              {status === 'running' && (
                <span className="flex items-center gap-1 text-[10px] font-mono text-amber-300">
                  <Loader2 className="h-3 w-3 animate-spin" />
                  {diffusionSpeaker
                    ? `${diffusionSpeaker} is speaking…`
                    : diffusionPhase
                      ? (diffusionPhase === 'initializing_memory'
                        ? 'initializing memory…'
                        : `${diffusionPhase.replace(/_/g, ' ')}…`)
                      : 'agents are speaking'}
                </span>
              )}
            </div>

            {diffusionSummary && (
              <p className="mt-2 text-[10px] font-mono text-slate-400">
                {diffusionSummary.messages} reactions ·{' '}
                {diffusionSummary.provider_calls} provider calls · coverage{' '}
                {(diffusionSummary.final_coverage * 100).toFixed(1)}%
                {typeof diffusionSummary.structured_assertions === 'number'
                  && (
                    <>
                      {' '}· {diffusionSummary.structured_assertions}{' '}
                      asserted
                      {diffusionSummary.assertion_fallbacks ? (
                        <>
                          {' '}· {diffusionSummary.assertion_fallbacks} prose
                          fallback
                        </>
                      ) : null}
                    </>
                  )}
              </p>
            )}
          </div>
        ) : (
        <div className="xl:col-span-5">
          <label className={FIELD_LABEL} htmlFor="deliberation-topic">
            Topic
          </label>
          <textarea
            id="deliberation-topic"
            data-deliberation-field="topic"
            value={topic}
            onChange={event => setTopic(event.target.value)}
            rows={2}
            placeholder="What should the personas deliberate?"
            className="w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-100 placeholder:text-slate-600 focus:border-fuchsia-500/60 focus:outline-none"
          />

          <label className={FIELD_LABEL + ' mt-2'} htmlFor="deliberation-scheme">
            Scheme note
          </label>
          <div className="flex items-center gap-1.5">
            <input
              id="deliberation-scheme"
              data-deliberation-field="scheme"
              value={scheme}
              onChange={event => setScheme(event.target.value)}
              className="min-w-0 flex-1 rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-[11px] font-mono text-slate-100 focus:border-fuchsia-500/60 focus:outline-none"
            />
            <button
              id="deliberation-open-schemas"
              type="button"
              onClick={() => void revealFolder('Schemas')}
              title="Open the Schemas folder in the system explorer"
              aria-label="Open the Schemas folder in the system explorer"
              className="flex h-[30px] w-[30px] shrink-0 items-center justify-center rounded-md border border-slate-700 bg-slate-950 text-slate-300 transition-colors hover:bg-slate-800 hover:text-white cursor-pointer"
            >
              <FolderOpen className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="mt-2 grid grid-cols-2 gap-2">
            <div>
              <label
                className={FIELD_LABEL}
                htmlFor="deliberation-max-chars"
              >
                Max chars
              </label>
              <input
                id="deliberation-max-chars"
                data-deliberation-field="max-chars"
                type="number"
                min={20}
                max={2000}
                value={maxChars}
                onChange={event => setMaxChars(
                  Math.max(20, Math.min(2000, Number(event.target.value) || 20)))}
                className={SELECT + ' w-full'}
              />
            </div>
            <div>
              <label
                className={FIELD_LABEL}
                htmlFor="deliberation-observer-roster"
              >
                Observers
              </label>
              <select
                id="deliberation-observer-roster"
                data-deliberation-field="observer-roster"
                value={observerRoster}
                onChange={event => setObserverRoster(
                  event.target.value as ObserverRoster)}
                className={SELECT + ' w-full'}
              >
                <option value="scheme">Scheme roster</option>
                <option value="vault">Whole vault</option>
              </select>
            </div>
            <div>
              <label
                className={FIELD_LABEL}
                htmlFor="deliberation-on-disconnect"
              >
                On disconnect
              </label>
              <select
                id="deliberation-on-disconnect"
                data-deliberation-field="on-disconnect"
                value={onDisconnect}
                onChange={event => setOnDisconnect(
                  event.target.value as OnDisconnect)}
                className={SELECT + ' w-full'}
              >
                <option value="stop">Stop</option>
                <option value="continue">Continue</option>
              </select>
            </div>
            <div>
              <label
                className={FIELD_LABEL}
                htmlFor="deliberation-token-accounting"
              >
                Token accounting
              </label>
              <select
                id="deliberation-token-accounting"
                data-deliberation-field="token-accounting"
                value={tokenAccounting}
                onChange={event => setTokenAccounting(
                  event.target.value as TokenAccounting)}
                className={SELECT + ' w-full'}
              >
                <option value="strict">Strict</option>
                <option value="partial">Partial</option>
              </select>
            </div>
          </div>

          <label
            htmlFor="deliberation-memory-enabled"
            className="mt-3 flex cursor-pointer items-start gap-2 rounded-lg border border-sky-500/30 bg-sky-500/5 p-2"
          >
            <input
              id="deliberation-memory-enabled"
              data-deliberation-field="memory-enabled"
              type="checkbox"
              checked={memoryEnabled}
              onChange={event => setMemoryEnabled(event.target.checked)}
              className="mt-0.5 h-3.5 w-3.5 accent-sky-500"
            />
            <span>
              <span className="block text-xs font-semibold text-sky-200">
                Ground in Personal Belief Archive (RAG)
              </span>
              <span className="block text-[10px] text-slate-500">
                Uncheck for the memory-off ablation: no store opens, no
                embedding loads, and every turn records a disabled trace.
              </span>
            </span>
          </label>

          <label
            htmlFor="deliberation-apopsis-live-toggle"
            className="mt-2 flex cursor-pointer items-start gap-2 rounded-lg border border-cyan-500/30 bg-cyan-500/5 p-2"
          >
            <input
              id="deliberation-apopsis-live-toggle"
              data-deliberation-field="apopsis-live"
              type="checkbox"
              checked={liveEnabled}
              onChange={event => setLiveEnabled(event.target.checked)}
              className="mt-0.5 h-3.5 w-3.5 accent-cyan-500"
            />
            <span>
              <span className="block text-xs font-semibold text-cyan-200">
                Live Apopsis scoring
              </span>
              <span className="block text-[10px] text-slate-500">
                Score every committed turn with the local s-mDiCE engine, or
                the remote host when APOPSIS_BASE_URL is configured.
              </span>
            </span>
          </label>

          <div className="mt-3 flex flex-wrap items-center gap-2">
            <button
              id="deliberation-start"
              type="button"
              onClick={() => void begin()}
              disabled={startDisabled}
              className="flex items-center gap-1.5 rounded-md bg-fuchsia-600 px-3 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-fuchsia-500 disabled:cursor-not-allowed disabled:bg-slate-800 disabled:text-slate-500"
            >
              <Play className="h-3 w-3" />
              <span>Start run</span>
            </button>
            <button
              id="deliberation-stop"
              type="button"
              onClick={() => void stop()}
              disabled={status !== 'running' || !start}
              className="flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-semibold text-slate-200 transition-colors hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Square className="h-3 w-3" />
              <span>Stop</span>
            </button>
            {isPreviewing && (
              <span className="flex items-center gap-1 text-[10px] font-mono text-slate-500">
                <Loader2 className="h-3 w-3 animate-spin" />
                previewing
              </span>
            )}
          </div>
        </div>
        ))}

        <div className={showSettings ? 'xl:col-span-7' : ''}>
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <span
                id="deliberation-preview-memory"
                className={`rounded-full border px-2 py-0.5 text-[10px] font-mono ${
                  preview?.memory_enabled
                    ? 'border-sky-500/40 bg-sky-500/10 text-sky-300'
                    : preview
                      ? 'border-slate-600 bg-slate-900 text-slate-300'
                      : 'border-slate-700 bg-slate-950 text-slate-500'
                }`}
              >
                {liveMode ? 'Live providers' : memoryLabel}
              </span>
              {liveMode ? (
                <span className="text-[10px] font-mono text-slate-400">
                  {start?.roster.agents.length ?? 0} agents ·{' '}
                  {diffusionRounds} rounds ·{' '}
                  {diffusionSummary?.provider_calls ?? 0} provider calls
                </span>
              ) : preview && (
                <span className="text-[10px] font-mono text-slate-400">
                  {preview.turns?.length ?? 0} turns ·{' '}
                  {preview.agents?.length ?? 0} agents ·{' '}
                  {preview.provider_calls ?? 0} provider calls
                </span>
              )}
            </div>

            <div id="deliberation-preview" className="mt-2 space-y-1.5">
              {liveMode ? (
                <div className="flex flex-wrap gap-1">
                  {(start?.roster.agents ?? []).slice(0, 24).map(agent => (
                    <span
                      key={agent.agent_id}
                      title={`${agent.label} — ${agent.agent_id}`}
                      className={`rounded-full border px-2 py-0.5 text-[9px] font-mono ${
                        agent.role === 'speaker'
                          ? 'border-amber-500/40 bg-amber-500/10 text-amber-300'
                          : 'border-slate-700 bg-slate-900 text-slate-400'
                      }`}
                    >
                      <span className="block">
                        {agent.label} · {agent.model || 'default'}
                      </span>
                      <code className="block text-[8px] opacity-60">
                        {agent.agent_id}
                      </code>
                    </span>
                  ))}
                  {!start && (
                    <span className="text-[10px] text-slate-600">
                      Press Start diffusion; the first receiver reaction
                      appears as soon as its provider call returns.
                    </span>
                  )}
                </div>
              ) : preview?.agents && preview.agents.length > 0 ? (
                <div className="flex flex-wrap gap-1">
                  {preview.agents.map(agent => (
                    <span
                      key={agent.agent_id}
                      title={`${agent.label} — ${agent.agent_id}`}
                      className={`rounded-full border px-2 py-0.5 text-[9px] font-mono ${
                        agent.role === 'speaker'
                          ? 'border-fuchsia-500/40 bg-fuchsia-500/10 text-fuchsia-300'
                          : 'border-slate-700 bg-slate-900 text-slate-400'
                      }`}
                    >
                      <span className="block">
                        {agent.label} · {agent.model || 'default'} · {agent.role}
                      </span>
                      <code className="block text-[8px] opacity-60">
                        {agent.agent_id}
                      </code>
                    </span>
                  ))}
                </div>
              ) : (
                <p className="text-[10px] text-slate-600">
                  {preview
                    ? 'No roster resolved for this scheme.'
                    : 'A preview appears after a topic or scheme is set.'}
                </p>
              )}
              {!liveMode && preview?.warnings?.map(warning => (
                <p key={warning} className="text-[10px] text-amber-300/80">
                  {warning}
                </p>
              ))}
              {!liveMode && preview?.skipped?.map(row => (
                <p
                  key={`${row.agent_id}-${row.reason}`}
                  className="text-[10px] text-slate-500"
                >
                  skipped {row.agent_id}: {row.reason}
                </p>
              ))}
            </div>

            {liveMode && start?.warnings?.map(warning => (
              <p key={warning} className="mt-1 text-[10px] text-amber-300/80">
                {warning}
              </p>
            ))}
            {!liveMode && previewError && (
              <p
                id="deliberation-preview-error"
                className="mt-2 flex items-start gap-1.5 text-[10px] text-rose-300"
              >
                <AlertCircle className="mt-0.5 h-3 w-3 shrink-0" />
                <span>{previewError}</span>
              </p>
            )}
            {runError && (
              <p
                id="deliberation-run-error"
                className="mt-2 flex items-start gap-1.5 text-[10px] text-rose-300"
              >
                <AlertCircle className="mt-0.5 h-3 w-3 shrink-0" />
                <span>{runError}</span>
              </p>
            )}
            {final?.artifacts && (
              <div className="mt-2 flex flex-wrap gap-1.5 text-[9px] font-mono text-slate-500">
                {Object.entries(final.artifacts).map(([key, path]) => (
                  <span key={key} className="truncate">
                    {key}: {path}
                  </span>
                ))}
              </div>
            )}
            {diffusionAttitudeAudit && (
              <div className="mt-2">
                <AttitudeAuditPanel audit={diffusionAttitudeAudit} />
              </div>
            )}
          </div>

          {start && (
            <div
              id="deliberation-pane-tabs"
              className="mt-2 flex flex-wrap gap-1 rounded-lg border border-slate-800 bg-slate-950/60 p-1"
            >
              {([
                ['apopsis', 'Apopsis Live'],
                ['provenance', 'Provenance'],
                ['turns', 'Turns'],
              ] as const).map(([key, label]) => (
                <button
                  key={key}
                  id={`deliberation-tab-${key}`}
                  type="button"
                  aria-pressed={pane === key}
                  onClick={() => setPane(key)}
                  className={`rounded-md px-2 py-1 text-[10px] font-mono transition-colors ${
                    pane === key
                      ? 'bg-cyan-500/15 text-cyan-200'
                      : 'text-slate-500 hover:bg-slate-800 hover:text-slate-200'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          )}

          {start && (
            <div className={pane === 'provenance' ? 'mt-2' : 'hidden'}>
              <div
                id="deliberation-provenance"
                className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5"
              >
                <div className="flex flex-wrap items-center gap-2">
                  <span className="flex items-center gap-1 text-[10px] font-mono uppercase tracking-wider text-slate-500">
                    <Database className="h-3 w-3" />
                    provenance
                  </span>
                  <span
                    id="deliberation-memory-state"
                    className={`rounded-full border px-2 py-0.5 text-[10px] font-mono ${
                      memoryOn
                        ? 'border-sky-500/40 bg-sky-500/10 text-sky-300'
                        : 'border-slate-600 bg-slate-900 text-slate-300'
                    }`}
                  >
                    {memoryOn ? 'Memory on' : 'Memory off'}
                  </span>
                  {digest && (
                    <code
                      id="deliberation-digest"
                      data-digest={digest}
                      title={digest}
                      className="rounded border border-emerald-500/20 bg-emerald-500/5 px-1.5 py-0.5 text-[9px] font-mono text-emerald-300"
                    >
                      {digest.slice(0, 16)}
                    </code>
                  )}
                </div>

                {provenancePlaceholder && (
                  <p className="mt-1 text-[10px] font-mono text-slate-500">
                    {provenancePlaceholder}
                  </p>
                )}
                {manifestError && (
                  <p
                    id="deliberation-provenance-error"
                    className="mt-1 flex items-start gap-1.5 text-[10px] text-amber-300"
                  >
                    <AlertCircle className="mt-0.5 h-3 w-3 shrink-0" />
                    <span>{manifestError}</span>
                  </p>
                )}
                {memoryOn === false && (
                  <p className="mt-1 text-[10px] text-slate-500">
                    No store opened — every turn recorded a disabled trace.
                  </p>
                )}

                {rosterRows.length > 0 && (
                  <div className="mt-2 space-y-1">
                    {rosterRows.map(agent => {
                      const sha = agent.prompt_sha256 ?? '';
                      return (
                        <div
                          key={agent.agent_id}
                          id={`deliberation-roster-${domSafe(agent.agent_id)}`}
                          data-prompt-sha256={sha}
                          className="flex flex-wrap items-center gap-1.5 text-[9px] font-mono text-slate-500"
                        >
                          <BadgeCheck className="h-3 w-3 shrink-0 text-emerald-400" />
                          <span className="text-slate-300">{agent.label}</span>
                          <span className="text-slate-600">
                            {agent.model || 'default'}
                          </span>
                          {sha && (
                            <code
                              title={sha}
                              className="rounded border border-emerald-500/20 bg-emerald-500/5 px-1 text-emerald-300"
                            >
                              prompt {sha.slice(0, 12)}
                            </code>
                          )}
                          <span>seed {agent.seed ?? 'not set'}</span>
                          <span>top_p {agent.top_p ?? 'not set'}</span>
                          <span>max_tokens {agent.max_tokens ?? 'not set'}</span>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          )}

          {start && (
            <div className={pane === 'apopsis' ? 'mt-2' : 'hidden'}>
              {liveForRun ? (
                <ApopsisLiveView
                  snapshot={apopsisLive?.snapshot ?? null}
                  issue={start.topic}
                  roster={start.roster.agents}
                  source={liveSource}
                  status={liveStatus}
                  warnings={liveWarnings}
                  artifacts={apopsisLive?.snapshot.artifacts ?? null}
                />
              ) : liveMode ? (
                <div
                  id="apopsis-live-fallback"
                  data-apopsis-live-status="off"
                  className="rounded-lg border border-slate-800 bg-slate-950/60 px-2.5 py-1.5 text-[10px] font-mono text-slate-500"
                >
                  Live Apopsis off — the finished run is scored and its log’s
                  Apopsis tab shows the table.
                </div>
              ) : (
                <>
                  <div
                    id="apopsis-live-fallback"
                    data-apopsis-live-status="off"
                    className="mb-1.5 rounded-lg border border-slate-800 bg-slate-950/60 px-2.5 py-1.5 text-[10px] font-mono text-slate-500"
                  >
                    Live Apopsis off — read-only scores from the run folder.
                  </div>
                  <DeliberationApopsisPanel
                    user={user}
                    project={project}
                    personaFolder={personaFolder}
                    runDir={start.run_dir}
                    turns={turns}
                    read={apopsis}
                    onReload={() => requestApopsis(start.run_dir)}
                  />
                </>
              )}
            </div>
          )}

          {start && (
            <div
              className={pane === 'turns'
                ? 'mt-2 max-h-[340px] space-y-2 overflow-y-auto pr-1'
                : 'hidden'}
            >
              {turns.length === 0 ? (
                <p className="rounded-lg border border-dashed border-slate-800 px-3 py-4 text-center text-[10px] text-slate-600">
                  Committed turns appear here as the stream resolves them.
                </p>
              ) : (
                turns.map(record => (
                  <DeliberationTurnCard
                    key={record.turn.index}
                    record={record}
                    retrievals={
                      record.retrievals
                      ?? activeByTurn.get(
                        `${record.turn.index}:${record.turn.agent_id}`)
                      ?? []}
                    observerRetrievals={
                      observersByTurn.get(record.turn.index) ?? []}
                    apopsisScore={
                      liveScoresByTurn.get(record.turn.index)
                      ?? apopsisScoresByTurn.get(record.turn.index)}
                  />
                ))
              )}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
