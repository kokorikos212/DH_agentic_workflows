import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowUp,
  Check,
  ChevronRight,
  Download,
  File,
  FileCode2,
  FileJson,
  FileText,
  Folder,
  FolderPlus,
  FolderTree,
  HardDrive,
  Loader2,
  Lock,
  Maximize2,
  Minimize2,
  RefreshCw,
  Search,
  Star,
  Trash2,
  Upload,
  X,
} from 'lucide-react';

import {
  api,
  type UserFileEntry,
  type UserFileListResponse,
  type UserFileReadResponse,
  type VerseInfoResponse,
} from '../api';
import {
  SESSION_ENDED_EVENT,
  downloadWithAuth,
  hasActiveSession,
} from '../apiConfig';

interface UserDatabaseBrowserProps {
  userId: string;
  projectId?: string;
  /** Screen 1 Verse-safe management mode; Screen 2 keeps the read-only mode. */
  manage?: boolean;
  fullscreen?: boolean;
  onToggleFullscreen?: () => void;
}

const JUNK_UPLOAD_DIRS = new Set([
  '.git', 'node_modules', '__pycache__', '.venv',
]);

function formatBytes(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—';
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
  if (value < 1024 * 1024 * 1024) {
    return `${(value / (1024 * 1024)).toFixed(1)} MB`;
  }
  return `${(value / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function formatModified(value: string | undefined): string {
  if (!value) return '—';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleDateString('en-GB', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
  });
}

function FileIcon({ entry }: { entry: UserFileEntry }) {
  if (entry.kind === 'directory') {
    return <Folder className="h-4 w-4 text-amber-300" />;
  }
  const suffix = entry.name.split('.').pop()?.toLowerCase();
  if (suffix === 'json' || suffix === 'jsonl') {
    return <FileJson className="h-4 w-4 text-cyan-300" />;
  }
  if (suffix === 'md' || suffix === 'txt' || suffix === 'log') {
    return <FileText className="h-4 w-4 text-emerald-300" />;
  }
  if (suffix === 'py' || suffix === 'ts' || suffix === 'tsx' || suffix === 'js') {
    return <FileCode2 className="h-4 w-4 text-violet-300" />;
  }
  return <File className="h-4 w-4 text-slate-400" />;
}

export default function UserDatabaseBrowser({
  userId,
  projectId,
  manage = false,
  fullscreen = false,
  onToggleFullscreen,
}: UserDatabaseBrowserProps) {
  const [path, setPath] = useState('');
  const [listing, setListing] = useState<UserFileListResponse | null>(null);
  const [selected, setSelected] = useState<UserFileEntry | null>(null);
  const [preview, setPreview] = useState<UserFileReadResponse | null>(null);
  const [filter, setFilter] = useState('');
  const [loading, setLoading] = useState(false);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [error, setError] = useState('');
  const [reloadTick, setReloadTick] = useState(0);
  const previewAbortRef = useRef<AbortController | null>(null);

  const [verseInfo, setVerseInfo] = useState<VerseInfoResponse | null>(null);
  const [uploadBusy, setUploadBusy] = useState(false);
  const [actionBusy, setActionBusy] = useState(false);
  const [feedback, setFeedback] = useState<
    { text: string; tone: 'ok' | 'error' } | null
  >(null);
  const [suggestedRepository, setSuggestedRepository] =
    useState<string | null>(null);
  const [newFolderOpen, setNewFolderOpen] = useState(false);
  const [newFolderName, setNewFolderName] = useState('');
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const filesInputRef = useRef<HTMLInputElement | null>(null);

  const safeName = verseInfo?.name || `${userId || 'user'}_Verse`;
  const insideSafe = manage && (
    path === safeName || path.startsWith(`${safeName}/`));
  const safeSubPath = insideSafe
    ? path.slice(safeName.length).replace(/^\/+/, '')
    : '';

  const refreshVerse = useCallback(async () => {
    if (!manage || !userId || !hasActiveSession()) return null;
    try {
      const info = await api.verseInfo();
      setVerseInfo(info);
      return info;
    } catch (reason) {
      setFeedback({
        text: reason instanceof Error ? reason.message : String(reason),
        tone: 'error',
      });
      return null;
    }
  }, [manage, userId]);

  useEffect(() => {
    if (!manage || !userId || !hasActiveSession()) return;
    const controller = new AbortController();
    api.verseInfo(controller.signal)
      .then(info => {
        if (controller.signal.aborted) return;
        setVerseInfo(info);
        // Metadata GET ensures the safe folder exists; refresh the root
        // listing so it appears immediately.
        setReloadTick(value => value + 1);
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted) return;
        setFeedback({
          text: reason instanceof Error ? reason.message : String(reason),
          tone: 'error',
        });
      });
    return () => controller.abort();
  }, [manage, userId]);

  useEffect(() => {
    if (!manage) return;
    const input = folderInputRef.current;
    if (!input) return;
    input.setAttribute('webkitdirectory', '');
    input.setAttribute('directory', '');
  }, [manage]);

  useEffect(() => {
    let cancelled = false;
    if (!userId || !hasActiveSession()) {
      setListing(null);
      setSelected(null);
      setPreview(null);
      setLoading(false);
      return;
    }
    setLoading(true);
    setError('');
    const controller = new AbortController();
    const stop = () => controller.abort();
    window.addEventListener(SESSION_ENDED_EVENT, stop);
    api.userFiles(userId, path, controller.signal)
      .then(response => {
        if (cancelled || controller.signal.aborted) return;
        if (!response.ok) {
          throw new Error(response.error || 'Could not list the user database.');
        }
        setListing(response);
        setSelected(null);
        setPreview(null);
      })
      .catch((reason: unknown) => {
        if (cancelled || controller.signal.aborted) return;
        setListing(null);
        setError(reason instanceof Error ? reason.message : String(reason));
      })
      .finally(() => {
        if (!cancelled && !controller.signal.aborted) setLoading(false);
      });
    return () => {
      cancelled = true;
      window.removeEventListener(SESSION_ENDED_EVENT, stop);
      controller.abort();
      previewAbortRef.current?.abort();
    };
  }, [userId, path, reloadTick]);

  const entries = useMemo(() => {
    const rows = listing?.entries ?? [];
    const needle = filter.trim().toLocaleLowerCase();
    if (!needle) return rows;
    return rows.filter(entry =>
      entry.name.toLocaleLowerCase().includes(needle) ||
      entry.rel_path.toLocaleLowerCase().includes(needle));
  }, [listing, filter]);

  const repositories = verseInfo?.repositories ?? [];
  const repositoriesByPath = useMemo(
    () => new Map(repositories.map(row => [row.path, row])),
    [repositories],
  );
  const activeRepository = verseInfo?.active_repository || null;
  const shortcuts = useMemo(() => {
    const base = ['agents', 'projects', 'data'];
    return manage ? [...base, safeName] : base;
  }, [manage, safeName]);

  const breadcrumb = useMemo(() => {
    if (!path) return [];
    return path.split('/').filter(Boolean).map((part, index, parts) => ({
      label: part,
      path: parts.slice(0, index + 1).join('/'),
    }));
  }, [path]);

  function safeRelativeFor(entry: UserFileEntry): string | null {
    if (!manage) return null;
    const prefix = `${safeName}/`;
    if (!entry.rel_path.startsWith(prefix)) return null;
    const relative = entry.rel_path.slice(prefix.length);
    return relative || null;
  }

  async function openEntry(entry: UserFileEntry) {
    if (entry.kind === 'directory') {
      setPath(entry.rel_path);
      return;
    }
    if (!hasActiveSession()) return;
    setSelected(entry);
    setPreview(null);
    setPreviewLoading(true);
    previewAbortRef.current?.abort();
    const controller = new AbortController();
    previewAbortRef.current = controller;
    try {
      const response = await api.readUserFile(
        userId, entry.rel_path, controller.signal);
      if (controller.signal.aborted) return;
      setPreview(response);
    } catch (reason) {
      if (controller.signal.aborted) return;
      setPreview(null);
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      if (previewAbortRef.current === controller) {
        previewAbortRef.current = null;
      }
      if (!controller.signal.aborted) setPreviewLoading(false);
    }
  }

  function goUp() {
    if (listing?.parent !== null && listing?.parent !== undefined) {
      setPath(listing.parent);
    }
  }

  async function handleSetRepository(repository: string | null) {
    if (!manage) return;
    setActionBusy(true);
    setFeedback(null);
    try {
      const response = await api.setVerseRepository(repository);
      if (!response.ok) {
        throw new Error(response.error || 'Could not update repository.');
      }
      setSuggestedRepository(null);
      await refreshVerse();
      setFeedback({
        text: repository
          ? `Active agents repository: ${repository}`
          : 'Active repository cleared — project vault fallback applies.',
        tone: 'ok',
      });
    } catch (reason) {
      setFeedback({
        text: reason instanceof Error ? reason.message : String(reason),
        tone: 'error',
      });
    } finally {
      setActionBusy(false);
    }
  }

  async function handleUpload(
    fileList: FileList | null,
    mode: 'folder' | 'files',
  ) {
    if (!manage || !fileList || fileList.length === 0) return;
    const chosen: File[] = [];
    const paths: string[] = [];
    for (const file of Array.from(fileList)) {
      const relative = (
        mode === 'folder'
          ? (file as File & { webkitRelativePath?: string })
            .webkitRelativePath || file.name
          : file.name
      ).replace(/\\/g, '/');
      const segments = relative.split('/').filter(Boolean);
      if (segments.some(segment => JUNK_UPLOAD_DIRS.has(segment))) continue;
      chosen.push(file);
      paths.push(relative);
    }
    if (chosen.length === 0) {
      setFeedback({ text: 'No uploadable files selected.', tone: 'error' });
      return;
    }
    const destination = insideSafe ? safeSubPath : '';
    setUploadBusy(true);
    setFeedback(null);
    setSuggestedRepository(null);
    try {
      let response = await api.uploadVerse(
        chosen, paths, { destination });
      if (!response.ok && response.conflicts?.length) {
        const replace = window.confirm(
          `${response.conflicts.length} file(s) already exist in the Verse `
          + `safe (${response.conflicts.slice(0, 5).join(', ')}`
          + `${response.conflicts.length > 5 ? ', …' : ''}). Replace them?`,
        );
        if (!replace) {
          setFeedback({
            text: 'Upload cancelled — existing files were kept.',
            tone: 'ok',
          });
          return;
        }
        response = await api.uploadVerse(
          chosen, paths, { destination, overwrite: true });
      }
      if (!response.ok) {
        const quota = response.used_bytes !== undefined
          && response.quota_bytes !== undefined
          ? ` (used ${formatBytes(response.used_bytes)} / `
            + `${formatBytes(response.quota_bytes)})`
          : '';
        setFeedback({
          text: `${response.error || 'Upload failed.'}${quota}`,
          tone: 'error',
        });
        return;
      }
      const info = await refreshVerse();
      const topLevel = paths[0]?.includes('/')
        ? paths[0].split('/')[0]
        : null;
      const nextPath = topLevel
        ? [safeName, destination, topLevel].filter(Boolean).join('/')
        : path;
      if (nextPath && nextPath !== path) {
        setPath(nextPath);
      } else {
        setReloadTick(value => value + 1);
      }
      const detected = response.detected_repository || null;
      const activeNow = info?.active_repository
        ?? verseInfo?.active_repository
        ?? null;
      let note = `Uploaded ${response.uploaded ?? chosen.length} file(s) `
        + `(${formatBytes(response.bytes ?? 0)}) to ${safeName}`
        + `${destination ? `/${destination}` : ''}.`;
      if (detected) {
        if (!activeNow) {
          const saved = await api.setVerseRepository(detected);
          if (saved.ok) {
            await refreshVerse();
            note += ` Agents found in ${detected} — set as active repository.`;
          }
        } else {
          setSuggestedRepository(detected);
          note += ` Agents found in ${detected}.`;
        }
      }
      setFeedback({ text: note, tone: 'ok' });
    } catch (reason) {
      setFeedback({
        text: reason instanceof Error ? reason.message : String(reason),
        tone: 'error',
      });
    } finally {
      setUploadBusy(false);
      if (folderInputRef.current) folderInputRef.current.value = '';
      if (filesInputRef.current) filesInputRef.current.value = '';
    }
  }

  async function handleCreateFolder() {
    if (!manage || !insideSafe) return;
    const clean = newFolderName.trim()
      .replace(/\\/g, '/').replace(/^\/+|\/+$/g, '');
    if (!clean) {
      setFeedback({ text: 'Enter a folder name first.', tone: 'error' });
      return;
    }
    const relPath = safeSubPath ? `${safeSubPath}/${clean}` : clean;
    setActionBusy(true);
    setFeedback(null);
    try {
      const response = await api.makeVerseDir(relPath);
      if (!response.ok) {
        throw new Error(response.error || 'Could not create folder.');
      }
      setNewFolderOpen(false);
      setNewFolderName('');
      await refreshVerse();
      setReloadTick(value => value + 1);
      setFeedback({ text: `Created folder ${response.rel_path || relPath}.`, tone: 'ok' });
    } catch (reason) {
      setFeedback({
        text: reason instanceof Error ? reason.message : String(reason),
        tone: 'error',
      });
    } finally {
      setActionBusy(false);
    }
  }

  async function handleDelete(entry: UserFileEntry) {
    const relative = safeRelativeFor(entry);
    if (!manage || !relative) return;
    const repo = entry.kind === 'directory'
      ? repositoriesByPath.get(relative)
      : undefined;
    const activeWarning = repo?.is_active
      ? ' This is your active agents repository; deleting it clears the selection.'
      : '';
    const label = entry.kind === 'directory' ? 'folder' : 'file';
    if (!window.confirm(
      `Delete ${label} "${entry.rel_path}"?${activeWarning} `
      + 'This cannot be undone.',
    )) {
      return;
    }
    setActionBusy(true);
    setFeedback(null);
    try {
      const response = await api.deleteVerseEntry(relative);
      if (!response.ok) {
        throw new Error(response.error || 'Could not delete entry.');
      }
      await refreshVerse();
      if (selected?.rel_path === entry.rel_path) {
        setSelected(null);
        setPreview(null);
      }
      if (path === entry.rel_path || path.startsWith(`${entry.rel_path}/`)) {
        setPath(entry.rel_path.split('/').slice(0, -1).join('/'));
      } else {
        setReloadTick(value => value + 1);
      }
      setFeedback({
        text: `Deleted ${label} ${response.deleted || relative}`
          + `${response.cleared_repository ? ' — active repository cleared.' : '.'}`,
        tone: 'ok',
      });
    } catch (reason) {
      setFeedback({
        text: reason instanceof Error ? reason.message : String(reason),
        tone: 'error',
      });
    } finally {
      setActionBusy(false);
    }
  }

  const rootLabel = listing?.root_label || `data/users/${userId || '—'}`;
  const usedBytes = verseInfo?.used_bytes ?? 0;
  const quotaBytes = verseInfo?.quota_bytes ?? 0;
  const quotaPercent = quotaBytes > 0
    ? Math.min(100, (usedBytes / quotaBytes) * 100)
    : 0;

  return (
    <section
      id="user-database-browser"
      className="bg-slate-900 rounded-2xl border border-slate-800 shadow-sm overflow-hidden"
    >
      {manage && (
        <>
          <input
            ref={folderInputRef}
            type="file"
            multiple
            className="hidden"
            aria-hidden="true"
            tabIndex={-1}
            onChange={event => {
              void handleUpload(event.target.files, 'folder');
            }}
          />
          <input
            ref={filesInputRef}
            type="file"
            multiple
            className="hidden"
            aria-hidden="true"
            tabIndex={-1}
            onChange={event => {
              void handleUpload(event.target.files, 'files');
            }}
          />
        </>
      )}

      <div className="bg-gradient-to-r from-slate-900 via-slate-900 to-indigo-900/40 px-5 py-4 border-b border-slate-800">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 rounded-xl border border-indigo-500/30 bg-indigo-500/10 p-2 text-indigo-300">
              <FolderTree className="h-5 w-5" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-base font-semibold text-white tracking-tight">
                  {manage ? 'User Verse Safe & Account Files' : 'User Database Files'}
                </h2>
                <span className="rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2 py-0.5 font-mono text-[10px] uppercase tracking-wide text-indigo-200">
                  {manage ? 'Screen 1 configuration' : 'Read-only'}
                </span>
              </div>
              <p className="mt-0.5 text-xs text-slate-400">
                {manage
                  ? 'Configure your Verse safe: import folders from your computer, choose the active agents repository and manage account files. Folders outside the safe stay read-only.'
                  : 'Browse the account folder that stores agents, projects and generated indexes. Project files are created and deleted in the Studio workspace file explorer.'}
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <span className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-[10px] text-slate-400">
              {manage ? `data/users/${userId || '—'}/${safeName}` : rootLabel}
            </span>
            {manage && onToggleFullscreen && (
              <button
                type="button"
                onClick={onToggleFullscreen}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-[10px] font-medium text-slate-300 transition-colors hover:text-white"
                title={fullscreen ? 'Exit fullscreen' : 'Expand Verse workspace'}
              >
                {fullscreen
                  ? <Minimize2 className="h-3.5 w-3.5" />
                  : <Maximize2 className="h-3.5 w-3.5" />}
                <span>{fullscreen ? 'Exit' : 'Expand'}</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => setReloadTick(value => value + 1)}
              disabled={loading}
              className="rounded-lg border border-slate-700 bg-slate-950 p-1.5 text-slate-400 transition-colors hover:text-white disabled:opacity-50"
              title="Refresh this directory"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            </button>
          </div>
        </div>
      </div>

      <div className="space-y-3 p-4 sm:p-5">
        {manage && (
          <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 sm:p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="text-[10px] uppercase tracking-wide text-slate-500 font-mono">
                  Verse safe
                </div>
                <div className="font-mono text-xs text-white">{safeName}</div>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => folderInputRef.current?.click()}
                  disabled={uploadBusy || actionBusy}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                >
                  <Upload className="h-3.5 w-3.5" />
                  <span>{uploadBusy ? 'Uploading…' : 'Import folder'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => filesInputRef.current?.click()}
                  disabled={uploadBusy || actionBusy}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-[11px] font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-50"
                >
                  <Upload className="h-3.5 w-3.5" />
                  <span>Upload files</span>
                </button>
                {activeRepository ? (
                  <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/10 px-2 py-1 font-mono text-[10px] text-emerald-200">
                    <Check className="h-3 w-3" />
                    Active: {activeRepository}
                  </span>
                ) : (
                  <span className="rounded-full border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-[10px] text-slate-400">
                    No active repository — project vault fallback
                  </span>
                )}
                {activeRepository && (
                  <button
                    type="button"
                    onClick={() => {
                      void handleSetRepository(null);
                    }}
                    disabled={actionBusy || uploadBusy}
                    className="rounded-lg border border-slate-700 px-2 py-1 text-[10px] text-slate-300 hover:bg-slate-800 disabled:opacity-50"
                  >
                    Clear active repository
                  </button>
                )}
              </div>
            </div>

            <div className="space-y-1">
              <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] text-slate-400">
                <span>
                  Quota: {formatBytes(usedBytes)} / {formatBytes(quotaBytes)} ({quotaPercent.toFixed(1)}%)
                </span>
                <span>
                  {insideSafe
                    ? `Uploads land in ${safeName}/${safeSubPath || ''}`
                    : `Uploads land in ${safeName}/ root`}
                </span>
              </div>
              <div className="h-1.5 overflow-hidden rounded-full bg-slate-800">
                <div
                  className={`h-full transition-all ${
                    quotaPercent >= 80 ? 'bg-amber-400' : 'bg-indigo-500'
                  }`}
                  style={{ width: `${quotaPercent}%` }}
                />
              </div>
            </div>

            {repositories.length > 0 && (
              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-2">
                <div className="mb-1.5 text-[10px] uppercase tracking-wide font-mono text-slate-500">
                  Agents repositories in the Verse safe
                </div>
                <div className="flex flex-col gap-1.5">
                  {repositories.map(repo => (
                    <div
                      key={repo.path}
                      className="flex flex-wrap items-center justify-between gap-2 rounded border border-slate-800 bg-slate-950/70 px-2 py-1.5"
                    >
                      <div className="flex min-w-0 items-center gap-2">
                        <Folder className="h-3.5 w-3.5 shrink-0 text-amber-300" />
                        <span className="truncate font-mono text-[11px] text-slate-200">
                          {repo.path}
                        </span>
                        <span className="shrink-0 text-[10px] text-slate-500">
                          {repo.persona_count} persona{repo.persona_count === 1 ? '' : 's'}
                        </span>
                        {repo.is_active && (
                          <span className="rounded-full border border-emerald-500/40 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[9px] text-emerald-200">
                            Active
                          </span>
                        )}
                      </div>
                      {!repo.is_active && (
                        <button
                          type="button"
                          onClick={() => {
                            void handleSetRepository(repo.path);
                          }}
                          disabled={actionBusy || uploadBusy}
                          className="inline-flex items-center gap-1 rounded border border-indigo-500/40 bg-indigo-500/10 px-2 py-1 text-[10px] font-medium text-indigo-200 hover:bg-indigo-500/20 disabled:opacity-50"
                        >
                          <Star className="h-3 w-3" />
                          Use as agents repository
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {feedback && (
              <div
                className={`rounded-lg border px-3 py-2 text-[11px] ${
                  feedback.tone === 'error'
                    ? 'border-red-500/30 bg-red-500/10 text-red-200'
                    : 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
                }`}
              >
                {feedback.text}
                {suggestedRepository && (
                  <button
                    type="button"
                    onClick={() => {
                      void handleSetRepository(suggestedRepository);
                    }}
                    disabled={actionBusy || uploadBusy}
                    className="ml-2 inline-flex items-center gap-1 rounded border border-indigo-500/40 bg-indigo-500/10 px-2 py-0.5 text-[10px] font-medium text-indigo-200 hover:bg-indigo-500/20 disabled:opacity-50"
                  >
                    <Star className="h-3 w-3" />
                    Use {suggestedRepository} as agents repository
                  </button>
                )}
              </div>
            )}
          </div>
        )}

        <div className="flex flex-col gap-2 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex min-w-0 flex-wrap items-center gap-1 text-[11px] text-slate-400">
            <button
              type="button"
              onClick={() => setPath('')}
              className="rounded px-1.5 py-1 font-mono text-slate-300 hover:bg-slate-800 hover:text-white"
              title="Go to the user database root"
            >
              {rootLabel}
            </button>
            {breadcrumb.map((part, index) => (
              <React.Fragment key={part.path}>
                <ChevronRight className="h-3 w-3 text-slate-600" />
                <button
                  type="button"
                  onClick={() => setPath(part.path)}
                  className={`max-w-[160px] truncate rounded px-1.5 py-1 font-mono hover:bg-slate-800 hover:text-white ${
                    index === breadcrumb.length - 1 ? 'text-cyan-200' : 'text-slate-300'
                  }`}
                >
                  {part.label}
                </button>
              </React.Fragment>
            ))}
            {listing?.parent !== null && listing?.parent !== undefined && (
              <button
                type="button"
                onClick={goUp}
                className="ml-1 inline-flex items-center gap-1 rounded border border-slate-800 bg-slate-950 px-1.5 py-1 text-[10px] text-slate-300 hover:text-white"
                title="Go to parent directory"
              >
                <ArrowUp className="h-3 w-3" />
                Up
              </button>
            )}
            {manage && insideSafe && (
              <button
                type="button"
                onClick={() => {
                  setNewFolderOpen(open => !open);
                  setNewFolderName('');
                }}
                className="ml-1 inline-flex items-center gap-1 rounded border border-indigo-800/70 bg-indigo-950/50 px-2 py-1 text-[10px] font-medium text-indigo-200 hover:bg-indigo-900/60"
              >
                <FolderPlus className="h-3 w-3" />
                New folder
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {shortcuts.map(shortcut => (
              <button
                key={shortcut}
                type="button"
                onClick={() => setPath(shortcut)}
                className="rounded-full border border-slate-800 bg-slate-950 px-2 py-1 text-[10px] font-mono text-slate-400 hover:border-indigo-500/40 hover:text-indigo-200"
              >
                {shortcut}/
              </button>
            ))}
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3 w-3 -translate-y-1/2 text-slate-500" />
              <input
                value={filter}
                onChange={event => setFilter(event.target.value)}
                placeholder="Filter this folder…"
                aria-label="Filter user database entries"
                className="w-48 rounded-lg border border-slate-800 bg-slate-950 py-1.5 pl-7 pr-7 text-[11px] text-slate-200 placeholder:text-slate-600 focus:border-indigo-500/60 focus:outline-none"
              />
              {filter && (
                <button
                  type="button"
                  onClick={() => setFilter('')}
                  className="absolute right-1.5 top-1/2 -translate-y-1/2 rounded p-0.5 text-slate-500 hover:text-slate-200"
                  title="Clear filter"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>
          </div>
        </div>

        {manage && insideSafe && newFolderOpen && (
          <div className="flex flex-wrap items-center gap-2 rounded-lg border border-slate-800 bg-slate-900/80 px-3 py-2">
            <span className="text-[10px] font-mono uppercase tracking-wide text-indigo-300">
              New folder in {safeName}/{safeSubPath || ''}
            </span>
            <input
              type="text"
              value={newFolderName}
              onChange={event => setNewFolderName(event.target.value)}
              onKeyDown={event => {
                if (event.key === 'Enter') {
                  event.preventDefault();
                  void handleCreateFolder();
                }
                if (event.key === 'Escape') {
                  setNewFolderOpen(false);
                  setNewFolderName('');
                }
              }}
              placeholder="folder name"
              autoFocus
              autoComplete="off"
              spellCheck={false}
              className="min-w-[160px] flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-[11px] text-white outline-none focus:border-indigo-500"
            />
            <button
              type="button"
              onClick={() => {
                void handleCreateFolder();
              }}
              disabled={actionBusy}
              className="rounded-lg bg-indigo-600 px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              {actionBusy ? 'Working…' : 'Create'}
            </button>
            <button
              type="button"
              onClick={() => {
                setNewFolderOpen(false);
                setNewFolderName('');
              }}
              className="rounded-lg border border-slate-700 px-2.5 py-1.5 text-[11px] text-slate-300 hover:bg-slate-800"
            >
              Cancel
            </button>
          </div>
        )}

        {error && (
          <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-[11px] text-red-200">
            {error}
          </div>
        )}

        <div
          className={`grid min-h-[420px] grid-cols-1 gap-4 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)] ${
            manage ? 'min-h-[560px]' : ''
          }`}
        >
          <div className="min-h-0 overflow-hidden rounded-xl border border-slate-800 bg-slate-950/70">
            <div className="flex items-center justify-between border-b border-slate-800 px-3 py-2 text-[10px] font-mono uppercase tracking-wide text-slate-500">
              <span>
                {loading ? 'Reading directory…' : `${entries.length} entries`}
              </span>
              <HardDrive className="h-3.5 w-3.5 text-slate-600" />
            </div>
            <div
              className={manage
                ? 'max-h-[calc(100dvh-24rem)] min-h-[360px] overflow-y-auto'
                : 'max-h-[560px] overflow-y-auto'}
            >
              {loading && (
                <div className="flex items-center gap-2 px-3 py-6 text-xs text-slate-400">
                  <Loader2 className="h-4 w-4 animate-spin text-indigo-300" />
                  Listing {path || rootLabel}…
                </div>
              )}
              {!loading && !entries.length && !error && (
                <div className="px-3 py-8 text-center text-[11px] text-slate-500">
                  {filter
                    ? 'No entries match this filter.'
                    : 'This folder is empty.'}
                </div>
              )}
              {!loading && entries.map(entry => {
                const isDirectory = entry.kind === 'directory';
                const relative = safeRelativeFor(entry);
                const repo = isDirectory && relative
                  ? repositoriesByPath.get(relative)
                  : undefined;
                const writableEntry = manage && relative !== null;
                return (
                  <div
                    key={entry.rel_path}
                    className={`flex items-center border-b border-slate-800/60 transition-colors last:border-b-0 ${
                      selected?.rel_path === entry.rel_path
                        ? 'bg-indigo-500/10'
                        : 'hover:bg-slate-900'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => void openEntry(entry)}
                      className="flex min-w-0 flex-1 items-center gap-2 px-3 py-2 text-left"
                    >
                      <FileIcon entry={entry} />
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="truncate text-[11px] font-medium text-slate-200">
                            {entry.name}
                          </span>
                          {repo && (
                            <span className="rounded-full border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[9px] text-amber-200">
                              {repo.persona_count} persona{repo.persona_count === 1 ? '' : 's'}
                            </span>
                          )}
                          {repo?.is_active && (
                            <span className="rounded-full border border-emerald-500/40 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[9px] text-emerald-200">
                              Active
                            </span>
                          )}
                        </div>
                        <div className="truncate font-mono text-[9px] text-slate-500">
                          {entry.rel_path}
                        </div>
                      </div>
                      <div className="shrink-0 text-right text-[9px] font-mono text-slate-500">
                        <div>{isDirectory ? 'DIR' : formatBytes(entry.size)}</div>
                        <div>{formatModified(entry.modified)}</div>
                      </div>
                      {isDirectory && (
                        <ChevronRight className="h-3 w-3 shrink-0 text-slate-600" />
                      )}
                    </button>
                    {writableEntry && (
                      <div className="flex shrink-0 items-center gap-1 pr-2">
                        {isDirectory && relative && (
                          repo?.is_active ? (
                            <span
                              className="rounded p-1 text-emerald-300"
                              title="Active agents repository"
                            >
                              <Star className="h-3 w-3 fill-current" />
                            </span>
                          ) : (
                            <button
                              type="button"
                              onClick={() => {
                                void handleSetRepository(relative);
                              }}
                              disabled={actionBusy || uploadBusy}
                              className="rounded p-1 text-slate-500 hover:bg-slate-800 hover:text-amber-300 disabled:opacity-40"
                              title="Use as agents repository"
                            >
                              <Star className="h-3 w-3" />
                            </button>
                          )
                        )}
                        <button
                          type="button"
                          onClick={() => {
                            void handleDelete(entry);
                          }}
                          disabled={actionBusy || uploadBusy}
                          className="rounded p-1 text-slate-500 hover:bg-rose-950/60 hover:text-rose-300 disabled:opacity-40"
                          title="Delete"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          <div className="min-h-[360px] rounded-xl border border-slate-800 bg-slate-950/70">
            {selected ? (
              <div className="flex h-full min-h-[360px] flex-col">
                <div className="border-b border-slate-800 p-3">
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <FileIcon entry={selected} />
                        <h3 className="truncate text-xs font-semibold text-white">
                          {selected.name}
                        </h3>
                      </div>
                      <div className="mt-1 truncate font-mono text-[10px] text-slate-500">
                        {selected.rel_path}
                      </div>
                    </div>
                    <div className="flex shrink-0 items-center gap-1.5">
                      <span className="rounded border border-slate-700 px-1.5 py-0.5 font-mono text-[9px] text-slate-400">
                        {formatBytes(selected.size)}
                      </span>
                      <button
                        type="button"
                        onClick={() => {
                          void downloadWithAuth(
                            api.userFileDownloadUrl(userId, selected.rel_path),
                            selected.name,
                          );
                        }}
                        className="rounded border border-slate-700 bg-slate-900 p-1 text-slate-400 hover:text-white"
                        title="Download this file"
                      >
                        <Download className="h-3 w-3" />
                      </button>
                      {manage && safeRelativeFor(selected) !== null && (
                        <button
                          type="button"
                          onClick={() => {
                            void handleDelete(selected);
                          }}
                          disabled={actionBusy || uploadBusy}
                          className="rounded border border-slate-700 bg-slate-900 p-1 text-slate-400 hover:text-rose-300 disabled:opacity-40"
                          title="Delete this file"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      )}
                    </div>
                  </div>
                  <div className="mt-1 text-[10px] text-slate-500">
                    Modified {formatModified(selected.modified)}
                  </div>
                </div>

                <div className="flex-1 overflow-y-auto p-3">
                  {previewLoading && (
                    <div className="flex items-center gap-2 text-[11px] text-slate-400">
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-300" />
                      Loading preview…
                    </div>
                  )}
                  {!previewLoading && preview && !preview.ok && (
                    <div className="space-y-2 text-[11px] text-amber-200">
                      <p>{preview.error}</p>
                      <button
                        type="button"
                        onClick={() => {
                          void downloadWithAuth(
                            api.userFileDownloadUrl(userId, selected.rel_path),
                            selected.name,
                          );
                        }}
                        className="inline-flex items-center gap-1 rounded border border-amber-500/40 bg-amber-500/10 px-2 py-1 font-medium text-amber-100"
                      >
                        <Download className="h-3 w-3" />
                        Download instead
                      </button>
                    </div>
                  )}
                  {!previewLoading && preview?.ok && preview.binary && (
                    <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3 text-[11px] text-slate-400">
                      <div className="flex items-center gap-2 text-slate-300">
                        <Lock className="h-3.5 w-3.5 text-amber-300" />
                        Binary file preview is not available.
                      </div>
                      <p className="mt-1">
                        Download the file if you need to inspect it outside
                        the Studio.
                      </p>
                    </div>
                  )}
                  {!previewLoading && preview?.ok && !preview.binary && (
                    <pre className="whitespace-pre-wrap break-words rounded-lg border border-slate-800 bg-slate-900/60 p-3 font-mono text-[11px] leading-relaxed text-slate-300">
                      {preview.content}
                    </pre>
                  )}
                  {!previewLoading && !preview && (
                    <div className="flex min-h-[220px] flex-col items-center justify-center text-center text-[11px] text-slate-500">
                      <FileText className="h-7 w-7 text-slate-600" />
                      <p className="mt-2">Select a file to preview its contents.</p>
                    </div>
                  )}
                </div>

                <div className="flex items-center justify-between border-t border-slate-800 px-3 py-2 text-[10px] text-slate-500">
                  <span>
                    {manage
                      ? (insideSafe ? 'Writable inside the Verse safe' : 'Read-only outside the Verse safe')
                      : 'Read-only user database view'}
                  </span>
                  <span className="font-mono">{formatModified(selected.modified)}</span>
                </div>
              </div>
            ) : (
              <div className="flex h-full min-h-[360px] flex-col items-center justify-center p-8 text-center">
                <FolderTree className="h-8 w-8 text-slate-600" />
                <p className="mt-2 text-xs font-medium text-slate-300">
                  {manage
                    ? 'Browse account files and configure your Verse safe'
                    : 'Browse your database folder'}
                </p>
                <p className="mt-1 max-w-xs text-[11px] text-slate-500">
                  {manage
                    ? 'Import folders or files into your Verse safe, set an agents repository, and manage safe contents. Account folders outside the safe remain read-only.'
                    : 'Open a folder to navigate; select a text file to preview it. Credential-bearing files are hidden by the server.'}
                </p>
              </div>
            )}
          </div>
        </div>

        <div className="flex items-center gap-1.5 text-[10px] text-slate-500">
          <Lock className="h-3 w-3" />
          {manage
            ? `Writable inside ${safeName}; account folders outside stay read-only. Every action is logged.`
            : `Read-only access to ${rootLabel}. Credential files are never listed or served.`}
        </div>
      </div>
    </section>
  );
}
