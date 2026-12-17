import { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Check,
  FilePenLine,
  FolderOpen,
  Loader2,
  Maximize2,
  MessageSquare,
  Mic,
  Minimize2,
  Minus,
  Pause,
  Play,
  Save,
  Send,
  Square,
  X,
} from 'lucide-react';

import {
  api,
  type CanvasChatMessage,
  type MemoryChunkView,
  type MemorySearchTrace,
} from '../api';
import { SESSION_ENDED_EVENT, hasActiveSession } from '../apiConfig';
import { sourcesFromTraces } from '../citations';
import CitedChatBubble from './CitedChatBubble';
import CitedText from './CitedText';
import DeepThoughtTraceCell from './DeepThoughtTraceCell';
import MemoryTelemetryDock from './MemoryTelemetryDock';
import MemoryTraceCell from './MemoryTraceCell';
import SavedConversationsPanel from './SavedConversationsPanel';
import type { GraphNodeData } from '../graph/vis';

/** The turn's transport state. ``pausing``/``resuming`` cover the gap between
 *  the button click and the server's acknowledgement: the stream is only
 *  really held once the ``paused`` envelope arrives. */
type PauseState = 'running' | 'pausing' | 'paused' | 'resuming';

/** Composer dictation: idle → recording → transcribing (Hugging Face
 *  Whisper on the server) → idle, with the transcript left as draft text. */
type VoiceState = 'idle' | 'recording' | 'transcribing';

/** A forgotten recording stops itself rather than growing without bound;
 *  the endpoint also enforces a byte ceiling. */
const MAX_RECORD_SECONDS = 120;

/** A studio-wide message delivered to every open leaf, once. */
export interface AgentChatBroadcast {
  id: number;
  text: string;
}

export interface CanvasAgentChatOverlayProps {
  user: string;
  project: string;
  /** Project-relative persona folder for this chat; empty keeps the vault. */
  personaFolder?: string;
  agent: GraphNodeData;
  /** This agent's own transcript. The parent stores one list per agent id,
   *  so switching nodes never mixes two personas' conversations. */
  messages: CanvasChatMessage[];
  onMessages: (
    updater: (previous: CanvasChatMessage[]) => CanvasChatMessage[]
  ) => void;
  /** Return to the prompt inspector for the same node. Omitted when the
   *  overlay is embedded in a larger workspace with its own header. */
  onClose?: () => void;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
  /** Embedded in the agent workspace: drop the back link, the agent title and
   *  the prompt shortcut, leaving the transcript, the status pill and the
   *  composer. The workspace's own dashboards own those affordances. */
  embedded?: boolean;
  /** Prefix every DOM id, so several cells can be mounted side by side.
   *  Without it the inspector keeps its original ids for stable tests. */
  domPrefix?: string;
  /** Label for the back button; the inspector calls it "Prompt inspector". */
  closeLabel?: string;
  /** Show a header toggle that grows this cell inside its own dock. */
  isExpanded?: boolean;
  onToggleExpand?: () => void;
  /** Collapse the whole chat window to a rail. The parent owns the collapsed
   *  layout; this control only requests it. */
  onMinimize?: () => void;
  /** Persist an edited system prompt into the agent's vault note. When
   *  omitted, the prompt button is hidden (read-only chat surfaces). */
  onSavePrompt?: (prompt: string) => Promise<void>;
  /** Whether this surface is on screen. Hidden leaves stay mounted so their
   *  streaming replies keep arriving; showing one catches the transcript up. */
  visible?: boolean;
  /** The latest studio-wide message. Each mounted leaf sends it once, queuing
   *  it while that leaf is still streaming its previous turn. */
  broadcast?: AgentChatBroadcast | null;
}

interface ChatDomIds {
  root: string;
  prompt: string;
  promptEdit: string;
  promptEditor: string;
  promptSave: string;
  promptCancel: string;
  promptError: string;
  promptNotice: string;
  status: string;
  input: string;
  stop: string;
  pause: string;
  continue: string;
  send: string;
  record: string;
  voiceError: string;
  minimize: string;
  expand: string;
  fullscreen: string;
}

function chatDomIds(prefix?: string): ChatDomIds {
  if (!prefix) {
    return {
      root: 'canvas-agent-chat',
      prompt: 'toggle-prompt-view',
      promptEdit: 'canvas-chat-prompt-edit',
      promptEditor: 'canvas-chat-prompt-editor',
      promptSave: 'canvas-chat-prompt-save',
      promptCancel: 'canvas-chat-prompt-cancel',
      promptError: 'canvas-chat-prompt-error',
      promptNotice: 'canvas-chat-prompt-notice',
      status: 'canvas-chat-status',
      input: 'canvas-chat-input',
      stop: 'canvas-chat-stop',
      pause: 'canvas-chat-pause',
      continue: 'canvas-chat-continue',
      send: 'canvas-chat-send',
      record: 'canvas-chat-record',
      voiceError: 'canvas-chat-voice-error',
      minimize: 'canvas-chat-minimize',
      expand: 'canvas-chat-expand',
      fullscreen: 'canvas-chat-fullscreen',
    };
  }
  return {
    root: prefix,
    prompt: `${prefix}-prompt`,
    promptEdit: `${prefix}-prompt-edit`,
    promptEditor: `${prefix}-prompt-editor`,
    promptSave: `${prefix}-prompt-save`,
    promptCancel: `${prefix}-prompt-cancel`,
    promptError: `${prefix}-prompt-error`,
    promptNotice: `${prefix}-prompt-notice`,
    status: `${prefix}-status`,
    input: `${prefix}-input`,
    stop: `${prefix}-stop`,
    pause: `${prefix}-pause`,
    continue: `${prefix}-continue`,
    send: `${prefix}-send`,
    record: `${prefix}-record`,
    voiceError: `${prefix}-voice-error`,
    minimize: `${prefix}-minimize`,
    expand: `${prefix}-expand`,
    fullscreen: `${prefix}-fullscreen`,
  };
}

/** Shared empty map, so a turn with no records does not allocate per render. */
const EMPTY_SOURCES = new Map<string, MemoryChunkView>();

/** The source map each assistant bubble renders against.
 *
 * A turn is everything after one user message. Every caller bubble in it
 * shares the union of the turn's traces, so a citation in an earlier bubble
 * still resolves against a record a later tool search returned. Peer cards
 * are not part of the union: their text is the peer's, and so are its
 * sources. */
function buildTurnSources(
  messages: CanvasChatMessage[]
): Map<number, Map<string, MemoryChunkView>> {
  const result = new Map<number, Map<string, MemoryChunkView>>();
  let start = -1;
  const closeTurn = (end: number) => {
    if (start < 0) return;
    const sources = new Map<string, MemoryChunkView>();
    for (let i = start + 1; i < end; i += 1) {
      const message = messages[i];
      if (message.role !== 'assistant' || message.peer || !message.memory) {
        continue;
      }
      for (const trace of message.memory) {
        for (const chunk of trace.chunks) {
          sources.set(chunk.chunk_id, chunk);
        }
      }
    }
    for (let i = start + 1; i < end; i += 1) {
      const message = messages[i];
      if (message.role === 'assistant' && !message.peer) {
        result.set(i, sources);
      }
    }
  };
  messages.forEach((message, index) => {
    if (message.role === 'user') {
      closeTurn(index);
      start = index;
    }
  });
  closeTurn(messages.length);
  return result;
}

/** A live chat cell for one vault agent.
 *
 * The persona prompt never travels through this component: the server reads
 * the note body for every message, and the browser only supplies the
 * transcript. That keeps an Obsidian edit live without a reload.
 */
export default function CanvasAgentChatOverlay({
  user,
  project,
  personaFolder,
  agent,
  messages,
  onMessages,
  onClose,
  onLog,
  embedded = false,
  domPrefix,
  closeLabel = 'Prompt inspector',
  isExpanded = false,
  onToggleExpand,
  onMinimize,
  onSavePrompt,
  visible = true,
  broadcast = null,
}: CanvasAgentChatOverlayProps) {
  const ids = chatDomIds(domPrefix);
  const [draft, setDraft] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [pauseState, setPauseState] = useState<PauseState>('running');
  const [promptOpen, setPromptOpen] = useState(false);
  const [promptDraft, setPromptDraft] = useState(agent.systemPrompt ?? '');
  const [promptSaving, setPromptSaving] = useState(false);
  const [promptError, setPromptError] = useState<string | null>(null);
  const [promptNotice, setPromptNotice] = useState<string | null>(null);
  // Slow System 2 is the deliberation default; the toggle is per chat cell
  // and the selector maps to the provider reasoning budget.
  const [deepThought, setDeepThought] = useState(true);
  const [thinkingTier, setThinkingTier] =
    useState<'auto' | 'standard' | 'deliberative'>('auto');
  const [showConversations, setShowConversations] = useState(false);
  const [sessionId] = useState(() => {
    if (typeof crypto !== 'undefined' && 'randomUUID' in crypto) {
      return `chat-${crypto.randomUUID()}`;
    }
    return `chat-${Date.now().toString(36)}`;
  });
  // The chat session can take over the viewport. Esc, the header toggle, or
  // switching away from this leaf leaves it.
  const [isChatFullscreen, setIsChatFullscreen] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const runIdRef = useRef<string | null>(null);
  const mountedRef = useRef(true);
  const stopRequestedRef = useRef(false);
  const pauseRequestedRef = useRef(false);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);

  // Composer dictation. The recorder holds the browser's microphone; the
  // upload controller lets a node switch abandon a transcription still on
  // the wire. The transcript is only ever draft text in this component.
  const [voiceState, setVoiceState] = useState<VoiceState>('idle');
  const [voiceSeconds, setVoiceSeconds] = useState(0);
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const recorderChunksRef = useRef<Blob[]>([]);
  const micStreamRef = useRef<MediaStream | null>(null);
  const voiceAbortRef = useRef<AbortController | null>(null);
  // Broadcasts this leaf has already taken. Initialised to the latest id so a
  // leaf that opens after a broadcast does not replay an old one.
  const processedBroadcastRef = useRef(broadcast?.id ?? 0);
  const pendingBroadcastsRef = useRef<AgentChatBroadcast[]>([]);

  useEffect(() => {
    if (!promptOpen) setPromptDraft(agent.systemPrompt ?? '');
  }, [agent.systemPrompt, promptOpen]);

  useEffect(() => {
    setIsChatFullscreen(false);
  }, [agent.id, visible]);

  useEffect(() => {
    if (!isChatFullscreen) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      event.preventDefault();
      // Exit the chat before the studio's own full-screen handler sees Esc.
      event.stopImmediatePropagation();
      setIsChatFullscreen(false);
    };
    window.addEventListener('keydown', onKey, true);
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      window.removeEventListener('keydown', onKey, true);
      document.body.style.overflow = previousOverflow;
    };
  }, [isChatFullscreen]);

  useEffect(() => {
    mountedRef.current = true;
    const stopSessionWork = () => {
      // Dictation and streaming die with the session: abandon any upload on
      // the wire, stop the recorder and release the microphone.
      voiceAbortRef.current?.abort();
      const recorder = recorderRef.current;
      if (recorder && recorder.state !== 'inactive') {
        recorder.onstop = null;
        recorder.stop();
      }
      recorderRef.current = null;
      micStreamRef.current?.getTracks().forEach(track => track.stop());
      micStreamRef.current = null;
      abortRef.current?.abort();
      runIdRef.current = null;
      if (mountedRef.current) setVoiceState('idle');
    };
    window.addEventListener(SESSION_ENDED_EVENT, stopSessionWork);
    return () => {
      window.removeEventListener(SESSION_ENDED_EVENT, stopSessionWork);
      mountedRef.current = false;
      // Cancel first: a generator held at a pause checkpoint is blocked in
      // the server and would not notice the socket closing on its own.
      const runId = runIdRef.current;
      if (runId && hasActiveSession()) {
        void api.cancelCanvasChat(runId).catch(() => undefined);
      }
      // A node switch unmounts the cell; stop spending tokens on a reply
      // nobody is looking at. The partial turn stays in that agent's list.
      abortRef.current?.abort();
      stopSessionWork();
    };
  }, []);

  useEffect(() => {
    const node = scrollRef.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, [messages]);

  // A hidden leaf skips the scroll above while its reply streams in; catch it
  // up to the bottom at the moment it becomes visible.
  useEffect(() => {
    if (!visible) return;
    const node = scrollRef.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, [visible]);

  const replaceLastAssistant = (
    patch: Partial<CanvasChatMessage> | null
  ) => {
    onMessages(previous => {
      const next = previous.slice();
      // Inter-agent cards sit between the caller's own bubbles, so "the
      // last assistant turn" is the last entry that is not a peer card.
      let index = -1;
      for (let i = next.length - 1; i >= 0; i -= 1) {
        if (next[i].role === 'assistant' && !next[i].peer) {
          index = i;
          break;
        }
      }
      if (index < 0) return previous;
      if (patch === null) {
        next.splice(index, 1);
      } else {
        next[index] = { ...next[index], ...patch };
      }
      return next;
    });
  };

  /** Issue the pause for a named run. Shared by the button and by a click
   *  that arrived before the start envelope carried the run id. */
  const issuePause = async (runId: string) => {
    try {
      const res = await api.pauseCanvasChat(runId);
      if (!res.ok) {
        // The reply finished between the click and the request; its final
        // envelope settles the cell, so just fall back to running.
        if (mountedRef.current) setPauseState('running');
        onLog?.(`Agent ${agent.label} pause was too late to take effect.`);
      }
    } catch (err) {
      if (mountedRef.current) setPauseState('running');
      const message = err instanceof Error ? err.message : String(err);
      onLog?.(`Agent ${agent.label} pause failed: ${message}`, 'warn');
    }
  };

  const send = async (overrideText?: string) => {
    const text = (overrideText ?? draft).trim();
    if (!text || isStreaming || !user || !project) return;
    if (overrideText === undefined) setDraft('');

    // History is what the user has already seen: failed turns are not sent
    // back, so an error bubble cannot become part of the persona's context.
    // Peer cards are excluded too: the caller already consumed each exchange
    // as a tool result, and re-sending it would duplicate that context.
    const history = messages
      .filter(message => !message.error && !message.peer
        && message.content.trim())
      .map(({ role, content }) => ({ role, content }));

    onMessages(previous => [
      ...previous,
      { role: 'user', content: text },
      { role: 'assistant', content: '' },
    ]);

    const controller = new AbortController();
    abortRef.current = controller;
    runIdRef.current = null;
    stopRequestedRef.current = false;
    pauseRequestedRef.current = false;
    // Distinguishes a provider that only fills `final.reply` from one that
    // streamed; a peer consultation can leave an empty continuation bubble
    // that must not be back-filled with already-rendered text.
    let sawDelta = false;
    setIsStreaming(true);
    setPauseState('running');
    try {
      const final = await api.canvasAgentChat(
        user,
        project,
        agent.id,
        text,
        history,
        {
          onStart: start => {
            runIdRef.current = start.run_id;
            if (stopRequestedRef.current) {
              // Stop landed before the run was named; release its worker so
              // an abort cannot leave a paused generator behind.
              void api.cancelCanvasChat(start.run_id)
                .catch(() => undefined);
              return;
            }
            if (pauseRequestedRef.current) {
              pauseRequestedRef.current = false;
              void issuePause(start.run_id);
            }
          },
          // The automatic retrieval arrives before the first delta; every
          // executed tool search follows its tool call. Attaching the trace
          // to the tail caller bubble is what makes the chips in that
          // bubble valid: the source map is read from these arrays.
          onMemorySearch: event => {
            onMessages(previous => {
              const next = previous.slice();
              const tail = next[next.length - 1];
              if (tail && tail.role === 'assistant' && !tail.peer) {
                next[next.length - 1] = {
                  ...tail,
                  memory: [...(tail.memory ?? []), event.trace],
                };
                return next;
              }
              next.push({
                role: 'assistant',
                content: '',
                memory: [event.trace],
              });
              return next;
            });
          },
          onDelta: chunk => {
            sawDelta = true;
            onMessages(previous => {
              const next = previous.slice();
              const tail = next[next.length - 1];
              if (tail && tail.role === 'assistant' && !tail.peer) {
                next[next.length - 1] = { ...tail, content: tail.content + chunk };
              }
              return next;
            });
          },
          // Each leg of an inter-agent exchange is its own card. The caller's
          // live bubble stays at the tail, so the continuation after the tool
          // result streams below the cards instead of replacing them.
          onAgentMessage: peer => {
            onMessages(previous => {
              const next = previous.slice();
              const tail = next[next.length - 1];
              let carried: MemorySearchTrace[] | undefined;
              if (tail && tail.role === 'assistant' && !tail.peer
                  && !tail.error && !tail.content.trim()) {
                // The caller had not said anything before consulting; do
                // not leave an empty "thinking" bubble above the cards.
                // The traces it already carries are this turn's evidence,
                // so hand them to the continuation bubble rather than
                // dropping them with the bubble: a citation from the
                // automatic search must keep resolving below the cards.
                carried = tail.memory;
                next.pop();
              }
              next.push({ role: 'assistant', content: '', peer });
              next.push({
                role: 'assistant',
                content: '',
                ...(carried?.length ? { memory: carried } : {}),
              });
              return next;
            });
          },
          // The acknowledgement envelopes are the only trustworthy signal
          // that the server stream has actually stopped or moved again.
          onPaused: () => {
            if (mountedRef.current) setPauseState('paused');
          },
          onResumed: () => {
            if (mountedRef.current) setPauseState('running');
          },
        },
        controller.signal,
        {
          deepThought,
          thinkingTier,
          sessionId,
          title: `${agent.label} chat`,
          personaFolder: personaFolder || undefined,
        }
      );

      if (!final.ok) {
        replaceLastAssistant({
          error: final.error || 'The agent could not answer.',
        });
        onLog?.(
          `Agent ${agent.label} chat failed: ${final.error || 'unknown error'}`,
          'warn'
        );
      } else if (!sawDelta && typeof final.reply === 'string') {
        // Some providers only fill the reply in the final envelope; use it
        // when no deltas arrived so the cell is never left blank. Once a
        // delta has rendered, final.reply would duplicate it.
        onMessages(previous => {
          const next = previous.slice();
          const tail = next[next.length - 1];
          if (tail && tail.role === 'assistant' && !tail.peer
              && !tail.content) {
            next[next.length - 1] = { ...tail, content: final.reply ?? '' };
          }
          return next;
        });
      }

      // A proxy can drop the per-search envelopes; the final trace list is
      // authoritative. Attach only the traces the bubbles do not already
      // show, matched on their identifying triple, so nothing renders twice.
      const finalTraces = final.memory;
      if (finalTraces?.length) {
        onMessages(previous => {
          const next = previous.slice();
          let index = -1;
          for (let i = next.length - 1; i >= 0; i -= 1) {
            if (next[i].role === 'assistant' && !next[i].peer) {
              index = i;
              break;
            }
          }
          if (index < 0) return previous;
          const target = next[index];
          const current = target.memory ?? [];
          const identity = (trace: {
            via: string;
            query: string;
            effective_query?: string;
            reason: string;
          }) =>
            `${trace.via}|${trace.effective_query || trace.query}|${trace.reason}`;
          const seen = new Set(current.map(identity));
          const missing = finalTraces.filter(
            trace => !seen.has(identity(trace))
          );
          if (missing.length === 0) return previous;
          next[index] = { ...target, memory: [...current, ...missing] };
          return next;
        });
      }

      if (final.deep_thought?.reasoning_text) {
        replaceLastAssistant({ deepThought: final.deep_thought });
      }
    } catch (err) {
      if (controller.signal.aborted) {
        if (stopRequestedRef.current) {
          replaceLastAssistant({ error: 'Stopped.' });
        } else {
          // Unmounted by a node switch: drop an empty placeholder, keep any
          // partial text or traces already received in that agent's own
          // transcript. A trace-only bubble is evidence, not a placeholder.
          onMessages(previous => {
            const next = previous.slice();
            const tail = next[next.length - 1];
            if (tail && tail.role === 'assistant' && !tail.peer
                && !tail.content && !tail.error && !tail.memory?.length) {
              next.pop();
            }
            return next;
          });
        }
        return;
      }
      const message = err instanceof Error ? err.message : String(err);
      replaceLastAssistant({ error: message });
      onLog?.(`Agent ${agent.label} chat failed: ${message}`, 'warn');
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
      if (mountedRef.current) {
        setIsStreaming(false);
        setPauseState('running');
      }
      runIdRef.current = null;
      pauseRequestedRef.current = false;
    }
  };

  // Take each broadcast once. A leaf still streaming queues it and sends it
  // when its current turn settles, so a slow agent is never skipped.
  useEffect(() => {
    if (broadcast && broadcast.id > processedBroadcastRef.current) {
      processedBroadcastRef.current = broadcast.id;
      pendingBroadcastsRef.current.push(broadcast);
    }
    if (isStreaming) return;
    const next = pendingBroadcastsRef.current.shift();
    if (next) void send(next.text);
  }, [broadcast, isStreaming]);

  const pause = () => {
    if (!isStreaming || pauseState !== 'running') return;
    setPauseState('pausing');
    const runId = runIdRef.current;
    if (!runId) {
      // The start envelope has not named the run yet (a click in the first
      // few milliseconds); issue the pause as soon as it does.
      pauseRequestedRef.current = true;
      return;
    }
    void issuePause(runId);
  };

  const resume = async () => {
    const runId = runIdRef.current;
    if (pauseState !== 'paused' || !runId) return;

    setPauseState('resuming');
    try {
      const res = await api.continueCanvasChat(runId);
      if (!res.ok) {
        // The turn ended while held; the final envelope is already coming.
        if (mountedRef.current) setPauseState('running');
      }
    } catch (err) {
      if (mountedRef.current) setPauseState('paused');
      const message = err instanceof Error ? err.message : String(err);
      onLog?.(`Agent ${agent.label} continue failed: ${message}`, 'warn');
    }
  };

  const stop = () => {
    stopRequestedRef.current = true;
    pauseRequestedRef.current = false;
    const runId = runIdRef.current;
    if (runId) {
      // A paused generator cannot see the aborted socket; cancel it so the
      // worker and the provider stream end now instead of at the budget.
      void api.cancelCanvasChat(runId).catch(() => undefined);
    }
    abortRef.current?.abort();
  };

  // ── Voice dictation ──────────────────────────────────────────────────────
  // The clip is uploaded to the local Hugging Face Whisper endpoint; its
  // transcript is inserted into the draft, never sent as a turn. The user
  // reviews it exactly like typed text.

  const releaseMicrophone = () => {
    micStreamRef.current?.getTracks().forEach(track => track.stop());
    micStreamRef.current = null;
  };

  const transcribeRecording = async (recorder: MediaRecorder) => {
    releaseMicrophone();
    const blob = new Blob(recorderChunksRef.current, {
      type: recorder.mimeType || 'audio/webm',
    });
    recorderChunksRef.current = [];
    recorderRef.current = null;
    if (!blob.size) {
      setVoiceError('The recording was empty — hold the mic button and speak.');
      setVoiceState('idle');
      return;
    }

    setVoiceState('transcribing');
    const controller = new AbortController();
    voiceAbortRef.current = controller;
    try {
      const res = await api.transcribeAudio(blob, controller.signal);
      if (!mountedRef.current) return;
      if (!res.ok || !res.text?.trim()) {
        setVoiceError(
          res.error || 'No speech was detected in this recording.'
        );
        onLog?.(
          `Agent ${agent.label} dictation failed: `
          + (res.error || 'empty transcript'),
          'warn'
        );
        return;
      }
      const text = res.text.trim();
      // Append to whatever the user already typed: dictation composes with
      // a draft, it does not replace it.
      setDraft(previous => {
        const base = previous.trimEnd();
        return base ? `${base} ${text}` : text;
      });
      setVoiceError(null);
      onLog?.(
        `Agent ${agent.label} dictation transcribed with `
        + `${res.model ?? 'Hugging Face Whisper'}.`
      );
      // Leave the caret in the composer so the reviewed text is editable.
      window.setTimeout(() => inputRef.current?.focus(), 0);
    } catch (err) {
      if (controller.signal.aborted) return;
      const message = err instanceof Error ? err.message : String(err);
      if (mountedRef.current) {
        setVoiceError(`Transcription failed: ${message}`);
        onLog?.(`Agent ${agent.label} dictation failed: ${message}`, 'warn');
      }
    } finally {
      if (voiceAbortRef.current === controller) voiceAbortRef.current = null;
      if (mountedRef.current) setVoiceState('idle');
    }
  };

  const startRecording = async () => {
    if (voiceState !== 'idle') return;
    setVoiceError(null);
    if (typeof MediaRecorder === 'undefined') {
      setVoiceError(
        'This browser does not support microphone recording.'
      );
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setVoiceError(
        'Microphone access needs a secure page — open the app on localhost '
        + 'or over HTTPS.'
      );
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (!mountedRef.current) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      const preferredType = [
        'audio/webm;codecs=opus',
        'audio/webm',
        'audio/mp4',
        'audio/ogg;codecs=opus',
      ].find(type => MediaRecorder.isTypeSupported(type));
      let recorder: MediaRecorder;
      try {
        recorder = preferredType
          ? new MediaRecorder(stream, { mimeType: preferredType })
          : new MediaRecorder(stream);
      } catch {
        recorder = new MediaRecorder(stream);
      }
      micStreamRef.current = stream;
      recorderChunksRef.current = [];
      recorderRef.current = recorder;
      recorder.ondataavailable = event => {
        if (event.data.size > 0) recorderChunksRef.current.push(event.data);
      };
      recorder.onerror = () => {
        setVoiceError(
          'The microphone recording failed. Check the device and try again.'
        );
        releaseMicrophone();
        recorderRef.current = null;
        if (mountedRef.current) setVoiceState('idle');
      };
      recorder.onstop = () => {
        void transcribeRecording(recorder);
      };
      recorder.start(250);
      setVoiceSeconds(0);
      setVoiceState('recording');
    } catch (err) {
      releaseMicrophone();
      if (!mountedRef.current) return;
      const name = err instanceof DOMException ? err.name : '';
      const message = name === 'NotAllowedError' || name === 'SecurityError'
        ? 'Microphone access is blocked. Allow it in the browser and try again.'
        : name === 'NotFoundError'
          ? 'No microphone was found. Connect one and try again.'
          : `Could not start the microphone: ${
            err instanceof Error ? err.message : String(err)
          }`;
      setVoiceError(message);
      onLog?.(`Agent ${agent.label} microphone failed: ${message}`, 'warn');
      setVoiceState('idle');
    }
  };

  const stopRecording = () => {
    const recorder = recorderRef.current;
    if (!recorder || recorder.state === 'inactive') {
      releaseMicrophone();
      setVoiceState('idle');
      return;
    }
    // Upload starts when the recorder's final dataavailable/stop fires; the
    // state moves now so the button cannot be pressed twice in the gap.
    setVoiceState('transcribing');
    recorder.stop();
  };

  // Tick the elapsed time and stop a forgotten recording at the ceiling.
  useEffect(() => {
    if (voiceState !== 'recording') return;
    setVoiceSeconds(0);
    const startedAt = Date.now();
    const timer = window.setInterval(() => {
      const elapsed = Math.min(
        MAX_RECORD_SECONDS,
        Math.floor((Date.now() - startedAt) / 1000)
      );
      setVoiceSeconds(elapsed);
      if (elapsed >= MAX_RECORD_SECONDS) stopRecording();
    }, 250);
    return () => window.clearInterval(timer);
  }, [voiceState]);

  const openPromptEditor = () => {
    if (!onSavePrompt) return;
    setPromptDraft(agent.systemPrompt ?? '');
    setPromptError(null);
    setPromptNotice(null);
    setPromptOpen(true);
  };

  const savePrompt = async () => {
    if (!onSavePrompt || promptSaving) return;
    if (!promptDraft.trim()) {
      setPromptError('The system prompt cannot be empty.');
      return;
    }
    setPromptSaving(true);
    setPromptError(null);
    try {
      await onSavePrompt(promptDraft);
      setPromptNotice('Saved to the vault note. The next message uses it.');
      setPromptOpen(false);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setPromptError(message);
    } finally {
      if (mountedRef.current) setPromptSaving(false);
    }
  };

  const isPaused = pauseState === 'paused' || pauseState === 'pausing';
  // Every trace the conversation produced, caller bubbles and peer cards
  // alike — the session dock's rows.
  const dockTraces = messages.flatMap(message => [
    ...(message.memory ?? []),
    ...(message.peer?.memory ?? []),
  ]);
  const turnSources = buildTurnSources(messages);
  const recordingClock = `${Math.floor(voiceSeconds / 60)}:${
    String(voiceSeconds % 60).padStart(2, '0')
  }`;
  const statusLabel = isStreaming
    ? pauseState === 'pausing'
      ? 'pausing'
      : pauseState === 'paused'
        ? 'paused'
        : pauseState === 'resuming'
          ? 'resuming'
          : 'live'
    : 'ready';

  return (
    <div
      id={ids.root}
      data-agent-id={agent.id}
      data-fullscreen={isChatFullscreen ? 'true' : 'false'}
      className={
        isChatFullscreen
          ? 'fixed inset-0 z-[120] flex h-dvh w-full flex-col bg-slate-950 p-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] sm:p-6'
          : 'flex h-full min-h-0 flex-col'
      }
    >
      <div
        className={
          isChatFullscreen
            ? 'mx-auto flex h-full min-h-0 w-full max-w-5xl flex-col rounded-xl border border-slate-800 bg-slate-900/90 p-3 shadow-2xl'
            : 'flex h-full min-h-0 flex-col'
        }
      >
      <div className="border-b border-slate-800 pb-3 flex items-start justify-between gap-2">
        {embedded ? (
          <div className="flex min-w-0 items-center gap-2">
            <MessageSquare className="h-3.5 w-3.5 shrink-0 text-slate-500" />
            <span className="text-[10px] font-mono uppercase tracking-wider text-slate-500">
              Active statements &amp; chat
            </span>
          </div>
        ) : (
          <div className="min-w-0">
            {onClose && (
              <button
                type="button"
                id={ids.prompt}
                onClick={onClose}
                className="flex items-center gap-1.5 text-[11px] font-medium text-slate-400 hover:text-white transition-colors cursor-pointer"
              >
                <ArrowLeft className="w-3 h-3" />
                <span>{closeLabel}</span>
              </button>
            )}
            <h2 className="text-base font-semibold text-white truncate mt-1.5">
              {agent.label}
            </h2>
            <div className="flex flex-wrap items-center gap-1.5 mt-1">
              <code className="text-[11px] text-slate-500 font-mono break-all">
                {agent.id}
              </code>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-sky-500/10 border border-sky-500/30 text-sky-300">
                model: {agent.model || 'default'}
              </span>
            </div>
          </div>
        )}
        <div className="mt-0.5 flex shrink-0 items-center gap-1.5">
          <button
            type="button"
            onClick={() => setShowConversations(true)}
            title="Saved conversations (Verse/conversations_log)"
            aria-label="Saved conversations"
            className="flex h-6 w-6 items-center justify-center rounded-md border border-slate-700 bg-slate-800 text-slate-300 transition-colors hover:bg-slate-700 hover:text-white cursor-pointer"
          >
            <FolderOpen className="h-3 w-3" />
          </button>
          {onSavePrompt && (
            <button
              type="button"
              id={ids.promptEdit}
              onClick={openPromptEditor}
              aria-expanded={promptOpen}
              title="Edit the system prompt in this agent's vault note"
              aria-label="Edit system prompt"
              className={`flex h-6 w-6 items-center justify-center rounded-md border transition-colors cursor-pointer ${
                promptOpen
                  ? 'border-fuchsia-500/60 bg-fuchsia-500/20 text-fuchsia-200'
                  : 'border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700 hover:text-white'
              }`}
            >
              <FilePenLine className="h-3 w-3" />
            </button>
          )}
          <span
            id={ids.status}
            data-status={statusLabel}
            className={`text-[10px] font-mono px-2 py-0.5 rounded-full border ${
              !isStreaming
                ? 'bg-slate-800/60 border-slate-700 text-slate-400'
                : pauseState === 'pausing' || pauseState === 'paused'
                  ? 'bg-amber-500/10 border-amber-500/30 text-amber-300'
                  : pauseState === 'resuming'
                    ? 'bg-sky-500/10 border-sky-500/30 text-sky-300'
                    : 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
            }`}
          >
            {statusLabel}
          </span>
          <button
            type="button"
            id={ids.fullscreen}
            onClick={() => setIsChatFullscreen(previous => !previous)}
            aria-pressed={isChatFullscreen}
            aria-label={isChatFullscreen
              ? 'Exit full screen chat'
              : 'Open chat full screen'}
            title={isChatFullscreen
              ? 'Leave full screen (Esc)'
              : 'Open this conversation full screen'}
            className="flex h-6 w-6 items-center justify-center rounded-md border border-slate-700 bg-slate-800 text-slate-300 transition-colors hover:bg-slate-700 hover:text-white cursor-pointer"
          >
            {isChatFullscreen ? (
              <Minimize2 className="h-3 w-3" />
            ) : (
              <Maximize2 className="h-3 w-3" />
            )}
          </button>
          {onMinimize && (
            <button
              type="button"
              id={ids.minimize}
              onClick={onMinimize}
              aria-label="Minimize chat window"
              title="Minimize this chat window and give the space back to the canvas"
              className="flex h-6 w-6 items-center justify-center rounded-md border border-slate-700 bg-slate-800 text-slate-300 transition-colors hover:bg-slate-700 hover:text-white cursor-pointer"
            >
              <Minus className="h-3 w-3" />
            </button>
          )}
          {onToggleExpand && (
            <button
              type="button"
              id={ids.expand}
              onClick={onToggleExpand}
              aria-expanded={isExpanded}
              aria-label={isExpanded ? 'Collapse chat' : 'Expand chat'}
              title={isExpanded
                ? 'Collapse this cell in the dock'
                : 'Expand this cell without closing the canvas'}
              className="flex h-6 w-6 items-center justify-center rounded-md border border-slate-700 bg-slate-800 text-slate-300 transition-colors hover:bg-slate-700 hover:text-white cursor-pointer"
            >
              {isExpanded ? (
                <Minimize2 className="h-3 w-3" />
              ) : (
                <Maximize2 className="h-3 w-3" />
              )}
            </button>
          )}
        </div>
      </div>

      {promptNotice && !promptOpen && (
        <div
          id={ids.promptNotice}
          className="mt-2 flex items-center gap-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1.5 text-[10px] text-emerald-200"
        >
          <Check className="h-3 w-3 shrink-0" />
          <span>{promptNotice}</span>
        </div>
      )}

      {promptOpen && (
        <div className="mt-2 rounded-lg border border-fuchsia-500/30 bg-slate-950/80 p-2.5">
          <div className="mb-1.5 flex items-center justify-between gap-2">
            <label
              htmlFor={ids.promptEditor}
              className="text-[10px] font-mono uppercase tracking-wider text-fuchsia-300"
            >
              System prompt · vault note body
            </label>
            <button
              type="button"
              id={ids.promptCancel}
              onClick={() => {
                setPromptOpen(false);
                setPromptError(null);
                setPromptDraft(agent.systemPrompt ?? '');
              }}
              aria-label="Cancel prompt editing"
              title="Cancel without saving"
              className="flex h-5 w-5 items-center justify-center rounded border border-slate-700 bg-slate-800 text-slate-400 transition-colors hover:bg-slate-700 hover:text-white cursor-pointer"
            >
              <X className="h-2.5 w-2.5" />
            </button>
          </div>
          <textarea
            id={ids.promptEditor}
            value={promptDraft}
            onChange={event => {
              setPromptDraft(event.target.value);
              setPromptError(null);
            }}
            rows={9}
            spellCheck={false}
            placeholder="Describe the agent's task and the exact system prompt it should receive."
            className="w-full resize-y rounded-md border border-slate-700 bg-slate-950 p-2 font-mono text-[11px] leading-relaxed text-slate-200 placeholder:text-slate-600 focus:border-fuchsia-500/60 focus:outline-none"
          />
          {promptError && (
            <div
              id={ids.promptError}
              role="alert"
              className="mt-1.5 flex items-start gap-1.5 text-[10px] text-amber-300"
            >
              <AlertCircle className="mt-0.5 h-3 w-3 shrink-0" />
              <span>{promptError}</span>
            </div>
          )}
          <div className="mt-2 flex items-center justify-between gap-2">
            <span className="text-[9px] text-slate-600">
              Frontmatter is preserved. Saved server-side.
            </span>
            <button
              type="button"
              id={ids.promptSave}
              onClick={() => { void savePrompt(); }}
              disabled={promptSaving || !promptDraft.trim()}
              className="flex items-center gap-1.5 rounded-md bg-fuchsia-600 px-2.5 py-1.5 text-[10px] font-semibold text-white transition-colors hover:bg-fuchsia-500 disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer"
            >
              {promptSaving ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <Save className="h-3 w-3" />
              )}
              <span>{promptSaving ? 'Saving…' : 'Save prompt'}</span>
            </button>
          </div>
        </div>
      )}

      <div
        ref={scrollRef}
        role="log"
        aria-live="polite"
        className="flex-1 min-h-0 overflow-y-auto py-3 space-y-3"
      >
        {messages.length === 0 && (
          <div className="h-full min-h-[180px] flex flex-col items-center justify-center text-center gap-2 px-4">
            <MessageSquare className="w-7 h-7 text-slate-700" />
            <p className="text-sm text-slate-400">
              Start a conversation with {agent.label}.
            </p>
            <p className="text-xs text-slate-600 max-w-[250px]">
              Its persona is the body of the vault note, re-read on every
              message.
            </p>
            <p className="text-xs text-slate-600 max-w-[250px]">
              It can message other agents in this workflow when it needs
              their view.
            </p>
          </div>
        )}

        {messages.map((message, index) => {
          if (message.peer) {
            const peer = message.peer;
            return (
              <div key={index} className="flex justify-center">
                <div
                  data-peer-direction={peer.direction}
                  data-peer-message-id={peer.message_id}
                  className={`w-full max-w-[96%] rounded-xl border px-3 py-2 text-[11px] leading-relaxed ${
                    peer.direction === 'failed'
                      ? 'border-amber-500/30 bg-amber-500/5'
                      : peer.direction === 'received'
                        ? 'border-emerald-500/25 bg-emerald-500/5'
                        : 'border-sky-500/25 bg-sky-500/5'
                  }`}
                >
                  <div className="mb-1 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wide">
                    {peer.direction === 'received' ? (
                      <ArrowLeft className="h-3 w-3 text-emerald-300" />
                    ) : peer.direction === 'failed' ? (
                      <AlertCircle className="h-3 w-3 text-amber-300" />
                    ) : (
                      <ArrowRight className="h-3 w-3 text-sky-300" />
                    )}
                    <span className="text-slate-300">{peer.from_label}</span>
                    <span className="text-slate-600">&rarr;</span>
                    <span className="text-slate-300">{peer.to_label}</span>
                    <span className="ml-auto font-normal normal-case text-slate-500">
                      {peer.direction === 'received'
                        ? 'agent reply'
                        : peer.direction === 'failed'
                          ? 'agent message failed'
                          : 'agent message'}
                    </span>
                  </div>
                  {peer.text && (
                    <div className="whitespace-pre-wrap break-words text-slate-200">
                      <CitedText
                        text={peer.text}
                        sources={sourcesFromTraces(peer.memory ?? [])}
                      />
                    </div>
                  )}
                  {peer.memory?.length ? (
                    <MemoryTraceCell traces={peer.memory} />
                  ) : null}
                  {peer.deep_thought ? (
                    <DeepThoughtTraceCell
                      trace={peer.deep_thought}
                      compact
                    />
                  ) : null}
                  {peer.error && (
                    <div className="mt-1 flex items-start gap-1.5 text-[11px] text-amber-300">
                      <AlertCircle className="mt-0.5 h-3 w-3 shrink-0" />
                      <span>{peer.error}</span>
                    </div>
                  )}
                </div>
              </div>
            );
          }
          const isUser = message.role === 'user';
          const isReplyTail = !isUser && index === messages.length - 1;
          const heldTail = isReplyTail && isStreaming && isPaused;
          return (
            <div
              key={index}
              className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}
            >
              <div
                data-message-role={message.role}
                className={`max-w-[92%] rounded-xl px-3 py-2 text-[12px] leading-relaxed whitespace-pre-wrap break-words ${
                  isUser
                    ? 'bg-fuchsia-600/20 border border-fuchsia-500/30 text-fuchsia-50'
                    : 'bg-slate-950 border border-slate-800 text-slate-200'
                }`}
              >
                {isUser ? (
                  message.content
                ) : (
                  <>
                    {!message.content && !message.error
                      && isReplyTail && isStreaming && (
                      heldTail ? (
                        <span className="inline-flex items-center gap-1 text-amber-300">
                          <Pause className="w-3 h-3" />
                          {pauseState === 'paused' ? 'paused' : 'pausing…'}
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-slate-500">
                          <Loader2 className="w-3 h-3 animate-spin" />
                          thinking…
                        </span>
                      )
                    )}
                    <CitedChatBubble
                      message={message}
                      sources={turnSources.get(index) ?? EMPTY_SOURCES}
                      isStreaming={isReplyTail && isStreaming}
                    />
                    {message.deepThought ? (
                      <DeepThoughtTraceCell trace={message.deepThought} />
                    ) : null}
                  </>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {embedded ? (
        <MemoryTelemetryDock traces={dockTraces} isStreaming={isStreaming} />
      ) : null}

      <div className="border-t border-slate-800 pt-3 space-y-2">
        <div className="flex flex-wrap items-center gap-2 rounded border border-slate-800 bg-slate-900/40 px-2 py-1">
          <label className="flex cursor-pointer items-center gap-1.5 text-[10px] text-slate-300">
            <input
              type="checkbox"
              checked={deepThought}
              onChange={event => setDeepThought(event.target.checked)}
              className="h-3 w-3 accent-violet-500"
            />
            <span>DeepThought (Slow System 2)</span>
          </label>
          <select
            value={thinkingTier}
            onChange={event => setThinkingTier(
              event.target.value as
                'auto' | 'standard' | 'deliberative')}
            disabled={!deepThought}
            title="Thinking ceiling: auto is the adaptive size"
            className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-[10px] text-slate-300 disabled:opacity-50"
          >
            <option value="auto">Auto · adaptive</option>
            <option value="standard">Standard · 1024 ceiling</option>
            <option value="deliberative">Deliberative · 4000 ceiling</option>
          </select>
          <span className="ml-auto font-mono text-[9px] text-slate-600">
            trace stays out of the transcript
          </span>
        </div>
        <textarea
          id={ids.input}
          ref={inputRef}
          value={draft}
          onChange={event => setDraft(event.target.value)}
          onKeyDown={event => {
            // Ctrl/Cmd+C in an empty composer with no selection is the
            // keyboard form of the red/green button: there is nothing to
            // copy, so the gesture pauses a live reply or resumes a held
            // one. Any draft text or selection keeps the native copy.
            if (
              (event.ctrlKey || event.metaKey)
              && !event.shiftKey
              && !event.altKey
              && event.key.toLowerCase() === 'c'
              && !draft.trim()
              && event.currentTarget.selectionStart
                === event.currentTarget.selectionEnd
            ) {
              if (isStreaming && pauseState === 'running') {
                event.preventDefault();
                pause();
                return;
              }
              if (isStreaming && pauseState === 'paused') {
                event.preventDefault();
                void resume();
                return;
              }
            }
            if (event.key === 'Enter' && !event.shiftKey) {
              event.preventDefault();
              void send();
            }
          }}
          rows={2}
          placeholder={`Message ${agent.label}…`}
          disabled={!user || !project}
          className="w-full resize-none rounded-lg bg-slate-950 border border-slate-800 focus:border-fuchsia-500/60 focus:outline-none p-2.5 text-[12px] text-slate-200 placeholder:text-slate-600 disabled:opacity-60"
        />
        {voiceError && (
          <p
            id={ids.voiceError}
            role="alert"
            className="flex items-start gap-1.5 text-[11px] text-amber-300"
          >
            <AlertCircle className="mt-0.5 h-3 w-3 shrink-0" />
            <span>{voiceError}</span>
          </p>
        )}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-[10px] text-slate-600">
            {voiceState === 'recording'
              ? `Recording ${recordingClock} · press stop to transcribe`
              : voiceState === 'transcribing'
                ? 'Transcribing with Hugging Face Whisper…'
                : 'Enter sends · Shift+Enter newline · Ctrl+C pauses'}
          </span>
          <div className="ml-auto flex items-center gap-1.5">
            <button
              type="button"
              id={ids.record}
              data-voice-state={voiceState}
              aria-pressed={voiceState === 'recording'}
              onClick={() => {
                if (voiceState === 'recording') stopRecording();
                else if (voiceState === 'idle') void startRecording();
              }}
              disabled={voiceState === 'transcribing' || !user || !project}
              title={
                voiceState === 'recording'
                  ? 'Stop and transcribe this recording'
                  : voiceState === 'transcribing'
                    ? 'Transcribing with Hugging Face Whisper — this can take a moment'
                    : 'Record a spoken message with the microphone; the transcript goes into the message box'
              }
              aria-label={
                voiceState === 'recording'
                  ? 'Stop recording and transcribe'
                  : voiceState === 'transcribing'
                    ? 'Transcribing recording'
                    : 'Record a voice message'
              }
              className={`flex h-7 items-center gap-1.5 rounded-lg border px-2 text-[11px] font-semibold transition-colors cursor-pointer disabled:cursor-wait disabled:opacity-70 ${
                voiceState === 'recording'
                  ? 'border-rose-500/60 bg-rose-600/20 text-rose-200 hover:bg-rose-600/30'
                  : 'border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700 hover:text-white'
              }`}
            >
              {voiceState === 'transcribing' ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : voiceState === 'recording' ? (
                <Square className="h-3 w-3 fill-current" />
              ) : (
                <Mic className="h-3 w-3" />
              )}
              <span>
                {voiceState === 'recording'
                  ? recordingClock
                  : voiceState === 'transcribing'
                    ? 'Transcribing'
                    : 'Speak'}
              </span>
              {voiceState === 'recording' && (
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-rose-400" />
              )}
            </button>
          {isStreaming ? (
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                id={ids.stop}
                onClick={stop}
                title="Stop and discard this reply"
                aria-label="Stop and discard this reply"
                className="flex items-center justify-center w-7 h-7 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-300 transition-colors cursor-pointer"
              >
                <Square className="w-3 h-3 fill-current" />
              </button>
              {pauseState === 'paused' || pauseState === 'resuming' ? (
                <button
                  type="button"
                  id={ids.continue}
                  onClick={() => { void resume(); }}
                  disabled={pauseState === 'resuming'}
                  title="Release the held reply where it stopped (Ctrl+C in the empty composer)"
                  className="flex items-center gap-1.5 bg-emerald-600 hover:bg-emerald-500 disabled:bg-emerald-900/70 disabled:text-emerald-300/80 text-white text-[11px] font-semibold px-3 py-1.5 rounded-lg transition-colors cursor-pointer disabled:cursor-wait"
                >
                  <Play className="w-3 h-3 fill-current" />
                  <span>{pauseState === 'resuming' ? 'Resuming…' : 'Continue'}</span>
                </button>
              ) : (
                <button
                  type="button"
                  id={ids.pause}
                  onClick={() => pause()}
                  disabled={pauseState === 'pausing'}
                  title="Hold this reply at its next chunk; Continue resumes the same stream (Ctrl+C in the empty composer)"
                  className="flex items-center gap-1.5 bg-rose-600 hover:bg-rose-500 disabled:bg-rose-900/70 disabled:text-rose-300/80 text-white text-[11px] font-semibold px-3 py-1.5 rounded-lg transition-colors cursor-pointer disabled:cursor-wait"
                >
                  <Pause className="w-3 h-3 fill-current" />
                  <span>{pauseState === 'pausing' ? 'Pausing…' : 'Pause'}</span>
                </button>
              )}
            </div>
          ) : (
            <button
              type="button"
              id={ids.send}
              onClick={() => { void send(); }}
              disabled={!draft.trim() || !user || !project}
              className="flex items-center gap-1.5 bg-fuchsia-600 hover:bg-fuchsia-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-[11px] font-semibold px-3 py-1.5 rounded-lg transition-colors cursor-pointer"
            >
              <Send className="w-3 h-3" />
              <span>Send</span>
            </button>
          )}
          </div>
        </div>
      </div>
      </div>
      {showConversations ? (
        <SavedConversationsPanel
          user={user}
          project={project}
          messages={messages}
          sessionId={sessionId}
          title={`${agent.label} chat`}
          onClose={() => setShowConversations(false)}
          onLoad={loaded => onMessages(() => loaded)}
          onLog={onLog}
        />
      ) : null}
    </div>
  );
}
