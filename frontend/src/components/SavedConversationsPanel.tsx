/** Browse, reload and export transcripts from Verse/conversations_log.
 *
 * The backend writes one JSON + Obsidian Markdown pair per chat session and
 * deliberation run. This drawer lists them for the active project, lets a
 * researcher reload one into the current chat viewer, and offers an explicit
 * "Save current" snapshot for the transcript in the browser right now.
 */
import { useCallback, useEffect, useState } from 'react';
import { Download, FolderOpen, RefreshCw, Save, X } from 'lucide-react';
import type {
  CanvasChatMessage,
  SavedConversationRecord,
  SavedConversationSummary,
} from '../api';
import { api } from '../api';
import { downloadWithAuth, hasActiveSession } from '../apiConfig';

export default function SavedConversationsPanel({
  user,
  project,
  messages,
  sessionId,
  title,
  onClose,
  onLoad,
  onLog,
}: {
  user: string;
  project: string;
  messages: CanvasChatMessage[];
  sessionId: string;
  title?: string;
  onClose: () => void;
  onLoad: (messages: CanvasChatMessage[]) => void;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
}) {
  const [rows, setRows] = useState<SavedConversationSummary[]>([]);
  const [directory, setDirectory] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const refresh = useCallback(async () => {
    if (!hasActiveSession()) {
      setRows([]);
      setDirectory('');
      setBusy(false);
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const result = await api.listConversations(user, project);
      setRows(result.conversations ?? []);
      setDirectory(result.directory ?? '');
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setError(message);
      onLog?.(`Could not list saved conversations: ${message}`, 'warn');
    } finally {
      setBusy(false);
    }
  }, [user, project, onLog]);

  useEffect(() => { void refresh(); }, [refresh]);

  const open = async (row: SavedConversationSummary) => {
    setBusy(true);
    setError(null);
    try {
      const record: SavedConversationRecord = await api.loadConversation(
        user, project, row.name);
      const loaded: CanvasChatMessage[] = (record.turns ?? [])
        .filter(turn => turn.role === 'user' || turn.role === 'assistant')
        .map(turn => ({
          role: turn.role as 'user' | 'assistant',
          content: turn.text,
          ...(turn.deep_thought?.reasoning_text
            ? { deepThought: turn.deep_thought as CanvasChatMessage['deepThought'] }
            : {}),
        }));
      onLoad(loaded);
      onLog?.(`Loaded conversation “${record.title || row.name}”`);
      onClose();
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setError(message);
    } finally {
      setBusy(false);
    }
  };

  const saveCurrent = async () => {
    const turns = messages
      .filter(message => !message.peer && message.content.trim())
      .map(message => ({
        role: message.role,
        content: message.content,
        deep_thought: message.deepThought ?? {},
      }));
    if (turns.length === 0) {
      setError('There is no transcript to save yet.');
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const result = await api.saveConversation({
        user_id: user,
        project_id: project,
        session_id: sessionId,
        title: title || 'Studio chat',
        turns,
      });
      onLog?.(`Saved conversation to ${result.json}`);
      await refresh();
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setError(message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      data-saved-conversations
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
      onClick={onClose}
    >
      <div
        className="flex max-h-[80vh] w-full max-w-2xl flex-col rounded-xl border border-slate-700 bg-slate-950 shadow-2xl"
        onClick={event => event.stopPropagation()}
      >
        <header className="flex items-center gap-2 border-b border-slate-800 px-3 py-2">
          <FolderOpen size={14} className="text-sky-300" />
          <div className="min-w-0">
            <h3 className="text-xs font-semibold text-slate-200">
              Saved Conversations
            </h3>
            <p className="truncate font-mono text-[9px] text-slate-500">
              {directory || 'Verse/conversations_log'}
            </p>
          </div>
          <div className="ml-auto flex items-center gap-1">
            <button
              type="button"
              onClick={() => { void saveCurrent(); }}
              disabled={busy}
              className="flex items-center gap-1 rounded border border-sky-700/60 bg-sky-500/10 px-2 py-1 text-[10px] text-sky-200 hover:bg-sky-500/20 disabled:opacity-50"
            >
              <Save size={11} /> Save current
            </button>
            <button
              type="button"
              onClick={() => { void refresh(); }}
              disabled={busy}
              className="rounded border border-slate-700 p-1 text-slate-400 hover:text-slate-200 disabled:opacity-50"
              title="Refresh"
            >
              <RefreshCw size={11} className={busy ? 'animate-spin' : ''} />
            </button>
            <button
              type="button"
              onClick={onClose}
              className="rounded border border-slate-700 p-1 text-slate-400 hover:text-slate-200"
              title="Close"
            >
              <X size={11} />
            </button>
          </div>
        </header>

        {error ? (
          <p className="border-b border-rose-900/40 bg-rose-950/20 px-3 py-1.5 text-[10px] text-rose-300">
            {error}
          </p>
        ) : null}

        <div className="min-h-0 flex-1 overflow-y-auto p-2">
          {rows.length === 0 ? (
            <p className="px-2 py-6 text-center text-[11px] text-slate-500">
              No saved conversations yet. Start a chat or run a
              deliberation; each completed turn is flushed here.
            </p>
          ) : (
            <ul className="space-y-1.5">
              {rows.map(row => (
                <li
                  key={row.name}
                  data-saved-conversation={row.conversation_id}
                  className="rounded border border-slate-800 bg-slate-900/50 px-2 py-1.5"
                >
                  <div className="flex items-center gap-2">
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-[11px] text-slate-200">
                        {row.title}
                      </p>
                      <p className="truncate font-mono text-[9px] text-slate-500">
                        {row.kind} · {row.turns} turns ·{' '}
                        {row.cognitive_mode || 'SYSTEM_2'} ·{' '}
                        {row.started_at || row.modified}
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => { void open(row); }}
                      disabled={busy}
                      className="rounded border border-sky-700/60 px-2 py-1 text-[9px] text-sky-200 hover:bg-sky-500/10 disabled:opacity-50"
                    >
                      Open
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        void downloadWithAuth(
                          api.conversationFileUrl(user, project, row.name),
                          row.name,
                        );
                      }}
                      className="rounded border border-slate-700 px-1.5 py-1 text-slate-400 hover:text-slate-200"
                      title="Download JSON"
                    >
                      <Download size={10} />
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        void downloadWithAuth(
                          api.conversationFileUrl(
                            user, project, row.markdown_name),
                          row.markdown_name,
                        );
                      }}
                      className="rounded border border-slate-700 px-1.5 py-1 text-slate-400 hover:text-slate-200"
                      title="Download Markdown"
                    >
                      <span className="font-mono text-[8px]">MD</span>
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </div>
  );
}
