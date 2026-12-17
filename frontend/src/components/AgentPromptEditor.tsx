import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Loader2,
  RefreshCw,
  Save,
  SlidersHorizontal,
} from 'lucide-react';

import { api } from '../api';

export interface AgentPromptSaved {
  systemPrompt: string;
  model: string;
  temperature: number | null;
  stage: string;
}

export interface AgentPromptEditorProps {
  user: string;
  project: string;
  agentId: string;
  /** Project-relative folder holding the persona notes (empty = legacy vault). */
  personaFolder?: string;
  /** Stable suffix for the dashboard's DOM ids; every workspace stays
   *  mounted, so a fixed id would be duplicated across agents. */
  domSuffix: string;
  /** Propagate the saved note so the card, the chat header and the next
   *  message all describe the same persona. */
  onSaved?: (note: AgentPromptSaved) => void;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
}

/** Read and edit the persona note behind one canvas agent.
 *
 * The note's frontmatter owns `model`, `temperature` and `stage`; its body is
 * the system prompt. The server stays the only writer: a save posts the four
 * fields and returns the note it actually wrote, and every other frontmatter
 * key is preserved. A note that failed to load is shown as an error with a
 * retry, never as an empty editor that could overwrite the persona.
 */
export default function AgentPromptEditor({
  user,
  project,
  agentId,
  personaFolder,
  domSuffix,
  onSaved,
  onLog,
}: AgentPromptEditorProps) {
  const suffix = domSuffix;
  const [isLoading, setIsLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [model, setModel] = useState('');
  const [temperature, setTemperature] = useState('');
  const [stage, setStage] = useState('');
  const [prompt, setPrompt] = useState('');
  const [notePath, setNotePath] = useState('');
  const [appliesTo, setAppliesTo] = useState('');
  const [isSaving, setIsSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [reloadSeq, setReloadSeq] = useState(0);

  // A parent re-render must not re-read the note: a reload clears unsaved
  // edits and the "Saved" notice. Keep the logger in a ref so `load` keeps
  // one identity until the user, the project or the agent actually changes.
  const onLogRef = useRef(onLog);
  useEffect(() => {
    onLogRef.current = onLog;
  }, [onLog]);

  const load = useCallback(async () => {
    if (!user || !project || !agentId) {
      setLoadError('Choose a user and project before editing a persona.');
      setIsLoading(false);
      return;
    }
    setIsLoading(true);
    setLoadError(null);
    setSaveError(null);
    setNotice(null);
    try {
      const res = await api.getAgentNote(
        user, project, agentId, personaFolder);
      if (!res.ok) {
        throw new Error(res.error || 'The persona note could not be read.');
      }
      setModel(res.model ?? '');
      setTemperature(
        typeof res.temperature === 'number' ? String(res.temperature) : ''
      );
      setStage(res.stage ?? '');
      setPrompt(res.system_prompt ?? '');
      setNotePath(res.note_path ?? '');
      setAppliesTo(res.applies_to ?? '');
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setLoadError(message);
      onLogRef.current?.(
        `Prompt read failed for ${agentId}: ${message}`, 'warn');
    } finally {
      setIsLoading(false);
    }
  }, [agentId, personaFolder, project, user]);

  useEffect(() => {
    void load();
  }, [load, reloadSeq]);

  const save = async () => {
    if (isSaving || isLoading || loadError) return;
    if (!prompt.trim()) {
      setSaveError('The system prompt cannot be empty.');
      return;
    }
    const trimmedModel = model.trim();
    if (trimmedModel.length > 200) {
      setSaveError('The model name is too long (200 characters at most).');
      return;
    }
    let parsedTemperature: number | undefined;
    if (temperature.trim() !== '') {
      const value = Number(temperature);
      if (!Number.isFinite(value) || value < 0 || value > 2) {
        setSaveError('Temperature must be a number between 0 and 2.');
        return;
      }
      parsedTemperature = value;
    }
    setIsSaving(true);
    setSaveError(null);
    setNotice(null);
    try {
      const res = await api.saveAgentNote(user, project, {
        agent_id: agentId,
        system_prompt: prompt,
        ...(personaFolder ? { persona_folder: personaFolder } : {}),
        // Omitted metadata leaves the note's current value unchanged; the
        // editor only sends what the user actually filled in.
        ...(trimmedModel ? { model: trimmedModel } : {}),
        ...(parsedTemperature !== undefined
          ? { temperature: parsedTemperature }
          : {}),
        stage,
      });
      if (!res.ok) {
        throw new Error(res.error || 'The persona note could not be saved.');
      }
      const savedModel = res.model ?? trimmedModel;
      setModel(savedModel);
      setTemperature(
        typeof res.temperature === 'number' ? String(res.temperature) : ''
      );
      setStage(res.stage ?? '');
      setPrompt(res.system_prompt ?? prompt);
      setNotePath(res.note_path ?? notePath);
      setNotice('Saved. Applies to the next run.');
      onSaved?.({
        systemPrompt: res.system_prompt ?? prompt,
        model: savedModel,
        temperature:
          typeof res.temperature === 'number' ? res.temperature : null,
        stage: res.stage ?? stage,
      });
      onLogRef.current?.(
        `Saved ${agentId}'s persona to ${res.note_path || 'its vault note'}.`
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setSaveError(message);
      onLogRef.current?.(`Prompt save failed for ${agentId}: ${message}`, 'warn');
    } finally {
      setIsSaving(false);
    }
  };

  return (
    <div
      id={`agent-prompt-dashboard-${suffix}`}
      className="flex h-full min-h-0 flex-col rounded-xl border border-slate-800 bg-slate-900/70"
    >
      <div className="flex items-center justify-between gap-2 border-b border-slate-800 px-3 py-2">
        <span className="flex items-center gap-1.5 text-[10px] font-mono uppercase tracking-wider text-slate-400">
          <SlidersHorizontal className="h-3 w-3 text-fuchsia-400" />
          Prompt engineering
        </span>
        <button
          type="button"
          id={`agent-prompt-reload-${suffix}`}
          onClick={() => setReloadSeq(seq => seq + 1)}
          disabled={isLoading || isSaving}
          title="Re-read the persona note from the vault"
          aria-label="Re-read the persona note"
          className="flex h-6 w-6 items-center justify-center rounded-md border border-slate-700 bg-slate-800 text-slate-300 transition-colors hover:bg-slate-700 hover:text-white disabled:cursor-wait disabled:opacity-50 cursor-pointer"
        >
          <RefreshCw className={`h-3 w-3 ${isLoading ? 'animate-spin' : ''}`} />
        </button>
      </div>

      <div className="min-h-0 flex-1 space-y-2.5 overflow-y-auto p-3">
        {isLoading ? (
          <div className="flex items-center gap-2 py-6 text-xs text-slate-400">
            <Loader2 className="h-4 w-4 animate-spin text-fuchsia-400" />
            Reading the persona note…
          </div>
        ) : loadError ? (
          <div
            id={`agent-prompt-error-${suffix}`}
            role="alert"
            className="flex items-start gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-2 text-[11px] text-amber-200"
          >
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>{loadError}</span>
          </div>
        ) : (
          <>
            <label className="block">
              <span className="text-[10px] font-mono uppercase tracking-wider text-slate-500">
                Model
              </span>
              <input
                id={`agent-prompt-model-${suffix}`}
                value={model}
                onChange={event => {
                  setModel(event.target.value);
                  setSaveError(null);
                  setNotice(null);
                }}
                placeholder="default"
                spellCheck={false}
                className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-[11px] text-slate-200 placeholder:text-slate-600 focus:border-fuchsia-500/60 focus:outline-none"
              />
            </label>

            <div className="grid grid-cols-2 gap-2">
              <label className="block">
                <span className="text-[10px] font-mono uppercase tracking-wider text-slate-500">
                  Temperature
                </span>
                <input
                  id={`agent-prompt-temperature-${suffix}`}
                  type="number"
                  min={0}
                  max={2}
                  step={0.05}
                  value={temperature}
                  onChange={event => {
                    setTemperature(event.target.value);
                    setSaveError(null);
                    setNotice(null);
                  }}
                  placeholder="—"
                  className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-[11px] text-slate-200 placeholder:text-slate-600 focus:border-fuchsia-500/60 focus:outline-none"
                />
              </label>
              <label className="block">
                <span className="text-[10px] font-mono uppercase tracking-wider text-slate-500">
                  Stage
                </span>
                <input
                  id={`agent-prompt-stage-${suffix}`}
                  value={stage}
                  onChange={event => {
                    setStage(event.target.value);
                    setSaveError(null);
                    setNotice(null);
                  }}
                  placeholder="—"
                  className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-[11px] text-slate-200 placeholder:text-slate-600 focus:border-fuchsia-500/60 focus:outline-none"
                />
              </label>
            </div>

            <label className="block">
              <span className="text-[10px] font-mono uppercase tracking-wider text-slate-500">
                System prompt · note body
              </span>
              <textarea
                id={`agent-prompt-body-${suffix}`}
                value={prompt}
                onChange={event => {
                  setPrompt(event.target.value);
                  setSaveError(null);
                  setNotice(null);
                }}
                rows={12}
                spellCheck={false}
                placeholder="Describe the agent's task and the exact system prompt it should receive."
                className="mt-1 w-full resize-y rounded-md border border-slate-700 bg-slate-950 p-2 font-mono text-[11px] leading-relaxed text-slate-200 placeholder:text-slate-600 focus:border-fuchsia-500/60 focus:outline-none"
              />
            </label>

            {saveError && (
              <div
                id={`agent-prompt-save-error-${suffix}`}
                role="alert"
                className="flex items-start gap-1.5 text-[10px] text-amber-300"
              >
                <AlertCircle className="mt-0.5 h-3 w-3 shrink-0" />
                <span>{saveError}</span>
              </div>
            )}

            {notice && (
              <p
                id={`agent-prompt-status-${suffix}`}
                className="text-[10px] text-emerald-300"
              >
                {notice}
              </p>
            )}

            <div className="flex items-center justify-between gap-2">
              <code
                id={`agent-prompt-note-path-${suffix}`}
                className="min-w-0 truncate text-[9px] font-mono text-slate-600"
                title={notePath}
              >
                {notePath || 'Vault note'}
              </code>
              <div className="flex shrink-0 items-center gap-2">
                {appliesTo && (
                  <span className="text-[9px] font-mono uppercase tracking-wide text-slate-500">
                    {appliesTo}
                  </span>
                )}
                <button
                  type="button"
                  id={`agent-prompt-save-${suffix}`}
                  onClick={() => { void save(); }}
                  disabled={isSaving || !prompt.trim()}
                  className="flex shrink-0 items-center gap-1.5 rounded-md bg-fuchsia-600 px-2.5 py-1.5 text-[10px] font-semibold text-white transition-colors hover:bg-fuchsia-500 disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer"
                >
                  {isSaving ? (
                    <Loader2 className="h-3 w-3 animate-spin" />
                  ) : (
                    <Save className="h-3 w-3" />
                  )}
                  <span>{isSaving ? 'Saving…' : 'Save'}</span>
                </button>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
