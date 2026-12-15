import { useEffect, useRef, useState } from 'react';
import { Loader2, Mic, Square } from 'lucide-react';

import { api } from '../api';
import { SESSION_ENDED_EVENT } from '../apiConfig';

/** Studio-wide dictation: one microphone for every open leaf. Stop uploads
 *  the clip to the same local Whisper endpoint the composer uses and hands
 *  the transcript to the studio, which broadcasts it once. */
type BroadcastState = 'idle' | 'recording' | 'transcribing';

const MAX_RECORD_SECONDS = 120;

export interface SpatialBroadcastControlsProps {
  /** At least one leaf is open; recording never opens tabs on its own. */
  canRecord: boolean;
  onBroadcast: (text: string) => void;
  /** True while recording or transcribing, so the strip stays mounted. */
  onRecordingChange?: (active: boolean) => void;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
}

function formatSeconds(seconds: number): string {
  const minutes = Math.floor(seconds / 60);
  const rest = seconds % 60;
  return `${String(minutes).padStart(2, '0')}:${String(rest).padStart(2, '0')}`;
}

export default function SpatialBroadcastControls({
  canRecord,
  onBroadcast,
  onRecordingChange,
  onLog,
}: SpatialBroadcastControlsProps) {
  const [state, setState] = useState<BroadcastState>('idle');
  const [seconds, setSeconds] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const recorderChunksRef = useRef<Blob[]>([]);
  const micStreamRef = useRef<MediaStream | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    const stopSessionWork = () => {
      abortRef.current?.abort();
      abortRef.current = null;
      const recorder = recorderRef.current;
      if (recorder && recorder.state !== 'inactive') {
        recorder.onstop = null;
        recorder.stop();
      }
      recorderRef.current = null;
      micStreamRef.current?.getTracks().forEach(track => track.stop());
      micStreamRef.current = null;
      if (mountedRef.current) setState('idle');
    };
    window.addEventListener(SESSION_ENDED_EVENT, stopSessionWork);
    return () => {
      window.removeEventListener(SESSION_ENDED_EVENT, stopSessionWork);
      mountedRef.current = false;
      abortRef.current?.abort();
      const recorder = recorderRef.current;
      if (recorder && recorder.state !== 'inactive') {
        recorder.onstop = null;
        recorder.stop();
      }
      recorderRef.current = null;
      micStreamRef.current?.getTracks().forEach(track => track.stop());
      micStreamRef.current = null;
    };
  }, []);

  // The studio keeps the tab strip mounted while a recording is in flight,
  // even if the last leaf closes.
  useEffect(() => {
    onRecordingChange?.(state !== 'idle');
  }, [state, onRecordingChange]);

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
      setError('The recording was empty.');
      setState('idle');
      return;
    }

    setState('transcribing');
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const res = await api.transcribeAudio(blob, controller.signal);
      if (!mountedRef.current || controller.signal.aborted) return;
      if (!res.ok || !res.text?.trim()) {
        const message = res.error || 'No speech was detected in this recording.';
        setError(message);
        onLog?.(`Broadcast transcription failed: ${message}`, 'warn');
        return;
      }
      const text = res.text.trim();
      setError(null);
      onLog?.(
        `Broadcast transcribed with ${res.model ?? 'Hugging Face Whisper'}.`
      );
      onBroadcast(text);
    } catch (err) {
      if (controller.signal.aborted || !mountedRef.current) return;
      const message = err instanceof Error ? err.message : String(err);
      setError(`Transcription failed: ${message}`);
      onLog?.(`Broadcast transcription failed: ${message}`, 'warn');
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
      if (mountedRef.current) setState('idle');
    }
  };

  const startRecording = async () => {
    if (state !== 'idle' || !canRecord) return;
    setError(null);
    if (typeof MediaRecorder === 'undefined') {
      setError('This browser does not support microphone recording.');
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setError(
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
        setError(
          'The microphone recording failed. Check the device and try again.'
        );
        releaseMicrophone();
        recorderRef.current = null;
        if (mountedRef.current) setState('idle');
      };
      recorder.onstop = () => {
        void transcribeRecording(recorder);
      };
      recorder.start(250);
      setSeconds(0);
      setState('recording');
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
      setError(message);
      onLog?.(`Broadcast microphone failed: ${message}`, 'warn');
      setState('idle');
    }
  };

  const stopRecording = () => {
    const recorder = recorderRef.current;
    if (!recorder || recorder.state === 'inactive') {
      releaseMicrophone();
      setState('idle');
      return;
    }
    // Upload starts when the recorder's final dataavailable/stop fires; the
    // state moves now so the button cannot be pressed twice in the gap.
    setState('transcribing');
    recorder.stop();
    releaseMicrophone();
  };

  // Tick the elapsed time and stop a forgotten recording at the ceiling.
  useEffect(() => {
    if (state !== 'recording') return;
    const startedAt = Date.now();
    const timer = window.setInterval(() => {
      const elapsed = Math.min(
        MAX_RECORD_SECONDS,
        Math.floor((Date.now() - startedAt) / 1000)
      );
      setSeconds(elapsed);
      if (elapsed >= MAX_RECORD_SECONDS) stopRecording();
    }, 250);
    return () => window.clearInterval(timer);
  }, [state]);

  const busy = state !== 'idle';
  return (
    <div className="flex items-center gap-1.5">
      <button
        type="button"
        id="spatial-broadcast-record"
        onClick={() => { void startRecording(); }}
        disabled={!canRecord || busy}
        title={
          canRecord
            ? 'Record one message and send it to every open agent'
            : 'Open an agent conversation first'
        }
        className="flex cursor-pointer items-center gap-1 rounded-md border border-rose-500/40 bg-rose-500/10 px-2 py-1 text-[10px] font-medium text-rose-200 transition-colors hover:bg-rose-500/20 disabled:cursor-not-allowed disabled:border-slate-700 disabled:bg-slate-900 disabled:text-slate-600"
      >
        <Mic className="h-3 w-3" />
        Record
      </button>
      <button
        type="button"
        id="spatial-broadcast-stop"
        onClick={stopRecording}
        disabled={state !== 'recording'}
        title="Stop recording and broadcast the transcript"
        className="flex cursor-pointer items-center gap-1 rounded-md border border-slate-700 bg-slate-900/90 px-2 py-1 text-[10px] font-medium text-slate-300 transition-colors hover:bg-slate-700 hover:text-white disabled:cursor-not-allowed disabled:border-slate-800 disabled:bg-slate-950 disabled:text-slate-600"
      >
        <Square className="h-2.5 w-2.5" />
        Stop
      </button>
      {state === 'recording' && (
        <span
          id="spatial-broadcast-status"
          className="flex items-center gap-1 text-[10px] font-mono text-rose-300"
        >
          <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-rose-400" />
          {formatSeconds(seconds)}
        </span>
      )}
      {state === 'transcribing' && (
        <span
          id="spatial-broadcast-status"
          className="flex items-center gap-1 text-[10px] font-mono text-slate-400"
        >
          <Loader2 className="h-3 w-3 animate-spin" />
          Transcribing…
        </span>
      )}
      {error && (
        <span
          id="spatial-broadcast-error"
          role="alert"
          className="max-w-[220px] truncate text-[10px] text-amber-300"
          title={error}
        >
          {error}
        </span>
      )}
    </div>
  );
}
