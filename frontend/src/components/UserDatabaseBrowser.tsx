import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowUp,
  ChevronRight,
  Download,
  File,
  FileCode2,
  FileJson,
  FileText,
  Folder,
  FolderTree,
  HardDrive,
  Loader2,
  Lock,
  RefreshCw,
  Search,
  X,
} from 'lucide-react';

import {
  api,
  type UserFileEntry,
  type UserFileListResponse,
  type UserFileReadResponse,
} from '../api';
import {
  SESSION_ENDED_EVENT,
  downloadWithAuth,
  hasActiveSession,
} from '../apiConfig';

interface UserDatabaseBrowserProps {
  userId: string;
  projectId?: string;
}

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

  const shortcuts = ['agents', 'projects', 'data'];

  const breadcrumb = useMemo(() => {
    if (!path) return [];
    return path.split('/').filter(Boolean).map((part, index, parts) => ({
      label: part,
      path: parts.slice(0, index + 1).join('/'),
    }));
  }, [path]);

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

  const rootLabel = listing?.root_label || `data/users/${userId || '—'}`;

  return (
    <section
      id="user-database-browser"
      className="bg-slate-900 rounded-2xl border border-slate-800 shadow-sm overflow-hidden"
    >
      <div className="bg-gradient-to-r from-slate-900 via-slate-900 to-indigo-900/40 px-5 py-4 border-b border-slate-800">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 rounded-xl border border-indigo-500/30 bg-indigo-500/10 p-2 text-indigo-300">
              <FolderTree className="h-5 w-5" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-base font-semibold text-white tracking-tight">
                  User Database Files
                </h2>
                <span className="rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2 py-0.5 font-mono text-[10px] uppercase tracking-wide text-indigo-200">
                  Read-only
                </span>
              </div>
              <p className="mt-0.5 text-xs text-slate-400">
                Browse the account folder that stores agents, projects and
                generated indexes. Project files are created and deleted in
                the Studio workspace file explorer.
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <span className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-[10px] text-slate-400">
              {rootLabel}
            </span>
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

        {error && (
          <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-[11px] text-red-200">
            {error}
          </div>
        )}

        <div className="grid min-h-[420px] grid-cols-1 gap-4 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
          <div className="min-h-0 overflow-hidden rounded-xl border border-slate-800 bg-slate-950/70">
            <div className="flex items-center justify-between border-b border-slate-800 px-3 py-2 text-[10px] font-mono uppercase tracking-wide text-slate-500">
              <span>
                {loading ? 'Reading directory…' : `${entries.length} entries`}
              </span>
              <HardDrive className="h-3.5 w-3.5 text-slate-600" />
            </div>
            <div className="max-h-[560px] overflow-y-auto">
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
              {!loading && entries.map(entry => (
                <button
                  key={entry.rel_path}
                  type="button"
                  onClick={() => void openEntry(entry)}
                  className={`flex w-full items-center gap-2 border-b border-slate-800/60 px-3 py-2 text-left transition-colors last:border-b-0 ${
                    selected?.rel_path === entry.rel_path
                      ? 'bg-indigo-500/10'
                      : 'hover:bg-slate-900'
                  }`}
                >
                  <FileIcon entry={entry} />
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[11px] font-medium text-slate-200">
                      {entry.name}
                    </div>
                    <div className="truncate font-mono text-[9px] text-slate-500">
                      {entry.rel_path}
                    </div>
                  </div>
                  <div className="shrink-0 text-right text-[9px] font-mono text-slate-500">
                    <div>{entry.kind === 'directory' ? 'DIR' : formatBytes(entry.size)}</div>
                    <div>{formatModified(entry.modified)}</div>
                  </div>
                  {entry.kind === 'directory' && (
                    <ChevronRight className="h-3 w-3 shrink-0 text-slate-600" />
                  )}
                </button>
              ))}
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
                  <span>Read-only user database view</span>
                  <span className="font-mono">{formatModified(selected.modified)}</span>
                </div>
              </div>
            ) : (
              <div className="flex h-full min-h-[360px] flex-col items-center justify-center p-8 text-center">
                <FolderTree className="h-8 w-8 text-slate-600" />
                <p className="mt-2 text-xs font-medium text-slate-300">
                  Browse your database folder
                </p>
                <p className="mt-1 max-w-xs text-[11px] text-slate-500">
                  Open a folder to navigate; select a text file to preview it.
                  Credential-bearing files are hidden by the server.
                </p>
              </div>
            )}
          </div>
        </div>

        <div className="flex items-center gap-1.5 text-[10px] text-slate-500">
          <Lock className="h-3 w-3" />
          Read-only access to {rootLabel}. Credential files are never listed
          or served.
        </div>
      </div>
    </section>
  );
}
